"""SFT Trainer implementing the supervised fine-tuning training loop.

Handles the full training lifecycle including:
- Epoch/step iteration with gradient accumulation
- Loss computation with masking (response-only loss)
- Evaluation on held-out data
- Logging to W&B and TensorBoard
- Checkpoint saving at configurable intervals
"""

import os
import logging

import torch
from torch.optim import Optimizer
from tqdm import tqdm

from src.models.loss import SFTLoss

logger = logging.getLogger(__name__)


class SFTTrainer:
    """Trainer for supervised fine-tuning of language models.

    Implements the training loop that iterates over instruction-response
    data, computes masked cross-entropy loss on response tokens only,
    and handles distributed training via the DeepSpeed strategy.

    Args:
        model: The Actor model to train.
        strategy: DeepSpeed training strategy for distributed ops.
        optim: Optimizer instance.
        train_dataloader: DataLoader for training data.
        eval_dataloader: DataLoader for evaluation data (optional).
        scheduler: Learning rate scheduler.
        max_norm: Maximum gradient norm for clipping.
        pretrain_mode: If True, compute loss on all tokens.
        batch_size: Global training batch size.
        max_epochs: Number of training epochs.
        tokenizer: Tokenizer (for checkpoint saving).
        save_hf_ckpt: Whether to save HuggingFace-format checkpoints.
        disable_ds_ckpt: Whether to disable DeepSpeed-format checkpoints.
    """

    def __init__(
        self,
        model,
        strategy,
        optim: Optimizer,
        train_dataloader,
        eval_dataloader,
        scheduler,
        max_norm: float = 1.0,
        pretrain_mode: bool = False,
        batch_size: int = 1,
        max_epochs: int = 2,
        tokenizer=None,
        save_hf_ckpt: bool = False,
        disable_ds_ckpt: bool = False,
    ) -> None:
        self.strategy = strategy
        self.epochs = max_epochs
        self.batch_size = batch_size
        self.max_norm = max_norm
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.scheduler = scheduler
        self.pretrain_mode = pretrain_mode
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = optim
        self.args = strategy.args
        self.save_hf_ckpt = save_hf_ckpt
        self.disable_ds_ckpt = disable_ds_ckpt

        self.loss_fn = SFTLoss()

        # MoE auxiliary loss support
        self.aux_loss = getattr(self.args, "aux_loss_coef", 0) > 1e-8

        # Logging backends
        self._wandb = None
        self._tensorboard = None
        if getattr(self.args, "use_wandb", None) and self.strategy.is_rank_0():
            import wandb

            self._wandb = wandb
            if not wandb.api.api_key:
                wandb.login(key=self.args.use_wandb)
            wandb.init(
                entity=getattr(self.args, "wandb_org", None),
                project=getattr(self.args, "wandb_project", "openrlhf_train_sft"),
                group=getattr(self.args, "wandb_group", None),
                name=getattr(self.args, "wandb_run_name", None),
                config=vars(self.args) if hasattr(self.args, "__dict__") else {},
                reinit=True,
            )
            wandb.define_metric("train/global_step")
            wandb.define_metric("train/*", step_metric="train/global_step", step_sync=True)
            wandb.define_metric("eval/global_step")
            wandb.define_metric("eval/*", step_metric="eval/global_step", step_sync=True)

        if (
            getattr(self.args, "use_tensorboard", None)
            and self._wandb is None
            and self.strategy.is_rank_0()
        ):
            from torch.utils.tensorboard import SummaryWriter

            os.makedirs(self.args.use_tensorboard, exist_ok=True)
            log_dir = os.path.join(
                self.args.use_tensorboard,
                getattr(self.args, "wandb_run_name", "sft_run"),
            )
            self._tensorboard = SummaryWriter(log_dir=log_dir)

    def fit(
        self,
        args,
        consumed_samples: int = 0,
        num_update_steps_per_epoch: int = None,
    ) -> None:
        """Run the SFT training loop.

        Args:
            args: CLI arguments namespace.
            consumed_samples: Number of samples already consumed (for checkpoint recovery).
            num_update_steps_per_epoch: Number of optimizer steps per epoch.
        """
        # Configure eval and save intervals
        eval_steps = getattr(args, "eval_steps", -1)
        save_steps = getattr(args, "save_steps", -1)
        if eval_steps == -1:
            eval_steps = num_update_steps_per_epoch or float("inf")
        if save_steps == -1:
            save_steps = float("inf")

        # Restore step from checkpoint
        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // (num_update_steps_per_epoch or 1)
        consumed_samples = consumed_samples % ((num_update_steps_per_epoch or 1) * args.train_batch_size)

        epoch_bar = tqdm(
            range(start_epoch, self.epochs),
            desc="Train epoch",
            disable=not self.strategy.is_rank_0(),
        )

        loss_sum = 0
        for epoch in range(start_epoch, self.epochs):
            # Set epoch for distributed sampler
            if hasattr(self.train_dataloader, "sampler") and hasattr(
                self.train_dataloader.sampler, "set_epoch"
            ):
                self.train_dataloader.sampler.set_epoch(epoch)

            step_bar = tqdm(
                range(len(self.train_dataloader)),
                desc=f"Train step of epoch {epoch}",
                disable=not self.strategy.is_rank_0(),
            )

            self.model.train()
            for inputs, attention_masks, loss_masks in self.train_dataloader:
                inputs = inputs.to(torch.cuda.current_device()).squeeze(1)
                attention_mask = attention_masks.to(torch.cuda.current_device()).squeeze(1)
                loss_mask = loss_masks.to(torch.cuda.current_device()).squeeze(1)

                per_token_log_probs, output = self.model(
                    inputs,
                    attention_mask=attention_mask,
                    return_output=True,
                    return_logprobs=True,
                    ring_attn_group=self.strategy.ring_attn_group,
                )

                # MoE auxiliary loss
                aux_loss = 0
                if self.aux_loss:
                    aux_loss = output.aux_loss

                gpt_loss = self.loss_fn(per_token_log_probs, loss_mask[:, :-1])
                loss = gpt_loss + aux_loss * getattr(self.args, "aux_loss_coef", 0)

                self.strategy.backward(loss, self.model, self.optimizer)
                self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)

                loss_sum += gpt_loss.item()
                logs_dict = {
                    "gpt_loss": gpt_loss.item(),
                    "lr": self.scheduler.get_last_lr()[0],
                }
                if self.aux_loss:
                    logs_dict["aux_loss"] = aux_loss.item()

                logs_dict = self.strategy.all_reduce(logs_dict)
                step_bar.set_postfix(logs_dict)
                step_bar.update()

                # Logging and checkpoints at gradient accumulation boundaries
                if step % self.strategy.accumulated_gradient == 0:
                    logs_dict["loss_mean"] = loss_sum / self.strategy.accumulated_gradient
                    loss_sum = 0
                    global_step = step // self.strategy.accumulated_gradient
                    client_states = {"consumed_samples": global_step * args.train_batch_size}
                    self._save_logs_and_checkpoints(
                        args, global_step, step_bar, logs_dict, client_states,
                        eval_steps, save_steps,
                    )

                step += 1

            epoch_bar.update()

        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()

    def _save_logs_and_checkpoints(
        self,
        args,
        global_step: int,
        step_bar,
        logs_dict: dict,
        client_states: dict,
        eval_steps: int,
        save_steps: int,
    ) -> None:
        """Handle logging, evaluation, and checkpoint saving."""
        logging_steps = getattr(args, "logging_steps", 1)

        if global_step % logging_steps == 0:
            if self._wandb is not None and self.strategy.is_rank_0():
                logs = {
                    f"train/{k}": v
                    for k, v in {**logs_dict, "global_step": global_step}.items()
                }
                self._wandb.log(logs)
            elif self._tensorboard is not None and self.strategy.is_rank_0():
                for k, v in logs_dict.items():
                    self._tensorboard.add_scalar(f"train/{k}", v, global_step)

        if global_step % eval_steps == 0:
            if self.eval_dataloader is not None and len(self.eval_dataloader) > 0:
                self._evaluate(self.eval_dataloader, global_step)

        if global_step % save_steps == 0:
            tag = f"global_step{global_step}"
            if not self.disable_ds_ckpt:
                ckpt_path = getattr(args, "ckpt_path", "./ckpt")
                max_ckpt_num = getattr(args, "max_ckpt_num", 3)
                max_ckpt_mem = getattr(args, "max_ckpt_mem", int(1e8))
                self.strategy.save_ckpt(
                    self.model.model if hasattr(self.model, "model") else self.model,
                    ckpt_path, tag, max_ckpt_num, max_ckpt_mem, client_states,
                )
            if self.save_hf_ckpt:
                ckpt_path = getattr(args, "ckpt_path", "./ckpt")
                save_path = os.path.join(ckpt_path, f"{tag}_hf")
                self.strategy.save_model(self.model, self.tokenizer, save_path)

    def _evaluate(self, eval_dataloader, steps: int = 0) -> None:
        """Run evaluation on the held-out dataset.

        Args:
            eval_dataloader: DataLoader for evaluation data.
            steps: Current global step (for logging).
        """
        times = 0
        self.model.eval()
        with torch.no_grad():
            loss_sum = 0
            step_bar = tqdm(
                range(len(eval_dataloader)),
                desc=f"Eval stage of steps {steps}",
                disable=not self.strategy.is_rank_0(),
            )

            for inputs, attention_masks, loss_masks in eval_dataloader:
                inputs = inputs.to(torch.cuda.current_device()).squeeze(1)
                attention_mask = attention_masks.to(torch.cuda.current_device()).squeeze(1)
                loss_mask = loss_masks.to(torch.cuda.current_device()).squeeze(1)

                per_token_log_probs = self.model(
                    inputs,
                    attention_mask=attention_mask,
                    return_logprobs=True,
                    ring_attn_group=self.strategy.ring_attn_group,
                )
                loss = self.loss_fn(per_token_log_probs, loss_mask[:, :-1])

                times += 1
                loss_sum += loss.item()
                bar_dict = {"eval gpt_loss": loss_sum / times}
                step_bar.update()
                logs = self.strategy.all_reduce(bar_dict)
                step_bar.set_postfix(logs)

            if self.strategy.is_rank_0():
                if self._wandb is not None:
                    wandb_logs = {
                        f"eval/{k}": v
                        for k, v in {**logs, "global_step": steps}.items()
                    }
                    self._wandb.log(wandb_logs)
                elif self._tensorboard is not None:
                    for k, v in logs.items():
                        self._tensorboard.add_scalar(f"eval/{k}", v, steps)

        self.model.train()
