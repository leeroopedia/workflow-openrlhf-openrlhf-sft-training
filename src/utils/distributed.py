"""DeepSpeed distributed training strategy.

Provides the DeepSpeedStrategy class that handles:
- Distributed process group initialization
- DeepSpeed config generation for ZeRO stages 2 and 3
- Optimizer creation with FusedAdam or CPU-offloaded Adam
- Model preparation (wrapping with DeepSpeed engine)
- Gradient synchronization and mixed-precision training
- Checkpoint saving and loading
"""

import os
import math
import logging
import shutil
from argparse import Namespace
from collections import defaultdict
from datetime import timedelta
from typing import Optional, Tuple, Union

import deepspeed
import torch
import torch.nn as nn
import torch.optim as optim
import transformers
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from peft import PeftModel, get_peft_model_state_dict
from torch import distributed as dist
from torch.optim import Optimizer
from torch.utils.data import DataLoader, DistributedSampler

from src.models.actor import Actor

logger = logging.getLogger(__name__)


def get_optimizer_grouped_parameters(
    model: nn.Module,
    weight_decay: float,
) -> list[dict]:
    """Separate model parameters into weight-decay and no-weight-decay groups.

    Bias and LayerNorm parameters are excluded from weight decay.

    Args:
        model: The model whose parameters to group.
        weight_decay: Weight decay coefficient.

    Returns:
        List of parameter group dicts for the optimizer.
    """
    no_decay = ["bias", "LayerNorm.weight", "layernorm.weight"]
    return [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]


def get_train_ds_config(
    offload: bool,
    stage: int = 2,
    param_dtype: str = "bf16",
    micro_train_batch_size: int = 1,
    grad_accum_dtype: Optional[str] = None,
    overlap_comm: bool = False,
) -> dict:
    """Generate a DeepSpeed training configuration.

    Args:
        offload: Whether to offload optimizer state to CPU.
        stage: ZeRO optimization stage (2 or 3).
        param_dtype: Model precision ("bf16" or "fp16").
        micro_train_batch_size: Per-GPU batch size.
        grad_accum_dtype: Data type for gradient accumulation.
        overlap_comm: Whether to overlap communication with computation.

    Returns:
        DeepSpeed config dictionary.
    """
    zero_config = {
        "stage": stage,
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "overlap_comm": overlap_comm,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "contiguous_gradients": True,
    }

    if stage == 3:
        zero_config["stage3_max_live_parameters"] = 1e9
        zero_config["stage3_max_reuse_distance"] = 1e9
        zero_config["stage3_prefetch_bucket_size"] = 5e8
        zero_config["stage3_param_persistence_threshold"] = 1e6

    if offload:
        zero_config["offload_optimizer"] = {
            "device": "cpu",
            "pin_memory": True,
        }

    precision_config = {}
    if param_dtype == "bf16":
        precision_config["bf16"] = {"enabled": True}
    else:
        precision_config["fp16"] = {"enabled": True}

    config = {
        "train_micro_batch_size_per_gpu": micro_train_batch_size,
        "zero_optimization": zero_config,
        "gradient_clipping": 1.0,
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
        **precision_config,
    }

    if grad_accum_dtype:
        if grad_accum_dtype == "fp32":
            config["data_types"] = {"grad_accum_dtype": "fp32"}

    return config


def get_eval_ds_config(
    offload: bool = False,
    stage: int = 0,
    param_dtype: str = "bf16",
) -> dict:
    """Generate a DeepSpeed evaluation configuration.

    Args:
        offload: Whether to offload parameters to CPU.
        stage: ZeRO stage for evaluation.
        param_dtype: Model precision.

    Returns:
        DeepSpeed config dictionary for evaluation.
    """
    zero_config = {"stage": stage}
    if offload:
        zero_config["offload_param"] = {"device": "cpu", "pin_memory": True}

    precision_config = {}
    if param_dtype == "bf16":
        precision_config["bf16"] = {"enabled": True}
    else:
        precision_config["fp16"] = {"enabled": True}

    return {
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": zero_config,
        **precision_config,
    }


class DeepSpeedStrategy:
    """Training strategy using DeepSpeed for distributed optimization.

    Manages the full lifecycle of distributed training: initialization,
    model wrapping, optimizer creation, gradient synchronization, and
    checkpoint management.

    Args:
        seed: Random seed for reproducibility.
        full_determinism: Enable fully deterministic training.
        max_norm: Maximum gradient norm for clipping.
        micro_train_batch_size: Per-GPU training batch size.
        train_batch_size: Global training batch size.
        zero_stage: DeepSpeed ZeRO optimization stage (0, 1, 2, or 3).
        args: Full argument namespace from CLI.
    """

    def __init__(
        self,
        seed: int = 42,
        full_determinism: bool = False,
        max_norm: float = 1.0,
        micro_train_batch_size: int = 1,
        train_batch_size: int = 128,
        zero_stage: int = 2,
        args: Optional[Namespace] = None,
    ) -> None:
        self.args = args
        self.stage = zero_stage
        self.train_batch_size = train_batch_size
        self.micro_train_batch_size = micro_train_batch_size
        self.param_dtype = getattr(args, "param_dtype", "bf16")
        self.seed = seed
        self.full_determinism = full_determinism
        self.max_norm = max_norm
        self.adam_offload = getattr(args, "adam_offload", False)
        self.grad_accum_dtype = getattr(args, "grad_accum_dtype", None)
        self.overlap_comm = getattr(args, "overlap_comm", False)
        self.time_steps = defaultdict(int)

        # Ring attention (default disabled)
        self.ring_attn_size = getattr(args, "ring_attn_size", 1)
        self.ring_attn_rank = 0

    def setup_distributed(self, timeout: timedelta = timedelta(minutes=60)) -> None:
        """Initialize the distributed training backend.

        Sets up DeepSpeed distributed process groups, configures
        deterministic behavior if requested, and computes gradient
        accumulation steps.

        Args:
            timeout: Timeout for distributed initialization.
        """
        if self.full_determinism:
            transformers.enable_full_determinism(self.seed)
        else:
            transformers.set_seed(self.seed)

        local_rank = getattr(self.args, "local_rank", -1)
        if local_rank != -1:
            os.environ["LOCAL_RANK"] = str(local_rank)

        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if local_rank != -1:
            torch.cuda.set_device(local_rank)

        deepspeed.init_distributed(timeout=timeout)

        self.world_size = dist.get_world_size()
        self.accumulated_gradient = (
            self.train_batch_size
            // self.micro_train_batch_size
            // self.world_size
        )

        logger.info(
            f"Distributed setup complete: world_size={self.world_size}, "
            f"accumulated_gradient={self.accumulated_gradient}"
        )

    @property
    def ring_attn_group(self):
        """Ring attention process group (None when ring_attn_size=1)."""
        return None

    def get_ds_train_config(self, is_actor: bool = True) -> dict:
        """Get DeepSpeed config for training.

        Args:
            is_actor: Whether this is the actor model config.

        Returns:
            DeepSpeed config dictionary.
        """
        return get_train_ds_config(
            offload=self.adam_offload,
            stage=self.stage,
            param_dtype=self.param_dtype,
            micro_train_batch_size=self.micro_train_batch_size,
            grad_accum_dtype=self.grad_accum_dtype,
            overlap_comm=self.overlap_comm,
        )

    def create_optimizer(self, model, **kwargs) -> Optimizer:
        """Create an optimizer for the model.

        Uses FusedAdam for GPU training or DeepSpeedCPUAdam when
        optimizer offloading is enabled.

        Args:
            model: The model (Actor or nn.Module) to optimize.
            **kwargs: Optimizer arguments (lr, betas, weight_decay).

        Returns:
            Configured optimizer.
        """
        if isinstance(model, Actor):
            model = model.model
        AdamOptimizer = DeepSpeedCPUAdam if self.adam_offload else FusedAdam
        optim_params = get_optimizer_grouped_parameters(
            model, kwargs.get("weight_decay", 0.0)
        )
        optim = AdamOptimizer(optim_params, **kwargs)
        return optim

    def prepare(
        self,
        models_and_optimizers: tuple,
    ) -> tuple:
        """Wrap models and optimizers with DeepSpeed engine.

        Args:
            models_and_optimizers: Tuple of (model, optimizer, scheduler).

        Returns:
            Tuple of DeepSpeed-wrapped (model, optimizer, scheduler).
        """
        model, optim, scheduler = models_and_optimizers
        ds_config = self.get_ds_train_config()
        ds_config["gradient_accumulation_steps"] = self.accumulated_gradient
        ds_config["gradient_clipping"] = self.max_norm

        inner_model = model.model if isinstance(model, Actor) else model
        engine, optim, _, scheduler = deepspeed.initialize(
            model=inner_model,
            optimizer=optim,
            config=ds_config,
            lr_scheduler=scheduler,
            dist_init_required=False,
        )

        if isinstance(model, Actor):
            model.model = engine
        else:
            model = engine

        return model, optim, scheduler

    def backward(self, loss: torch.Tensor, model, optimizer) -> None:
        """Backward pass through the DeepSpeed engine.

        Args:
            loss: Scalar loss tensor.
            model: The model (Actor or DeepSpeed engine).
            optimizer: The optimizer (unused, kept for API compatibility).
        """
        if isinstance(model, Actor):
            model.model.backward(loss)
        else:
            model.backward(loss)

    def optimizer_step(self, optimizer, model, scheduler) -> None:
        """Perform an optimizer step through the DeepSpeed engine.

        Args:
            optimizer: The optimizer (unused, handled by engine).
            model: The model (Actor or DeepSpeed engine).
            scheduler: The scheduler (unused, handled by engine).
        """
        if isinstance(model, Actor):
            model.model.step()
        else:
            model.step()

    def setup_dataloader(
        self,
        dataset,
        micro_batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        collate_fn=None,
    ) -> DataLoader:
        """Create a distributed DataLoader.

        Args:
            dataset: The dataset to load from.
            micro_batch_size: Per-GPU batch size.
            shuffle: Whether to shuffle data.
            drop_last: Whether to drop the last incomplete batch.
            collate_fn: Custom collation function.

        Returns:
            Configured DataLoader with DistributedSampler.
        """
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=dist.get_rank(),
            shuffle=shuffle,
        )
        return DataLoader(
            dataset,
            batch_size=micro_batch_size,
            sampler=sampler,
            drop_last=drop_last,
            collate_fn=collate_fn,
            pin_memory=True,
        )

    def save_model(
        self,
        model,
        tokenizer,
        output_dir: str,
    ) -> None:
        """Save model weights and tokenizer to disk.

        For LoRA models, saves only the adapter weights. For full models,
        gathers weights from all ZeRO partitions and saves in HuggingFace format.

        Args:
            model: The model (Actor or nn.Module) to save.
            tokenizer: The tokenizer to save alongside the model.
            output_dir: Directory to save the model to.
        """
        if dist.get_rank() == 0:
            os.makedirs(output_dir, exist_ok=True)

        inner_model = model.model if isinstance(model, Actor) else model

        # Unwrap DeepSpeed engine
        if hasattr(inner_model, "module"):
            inner_model = inner_model.module

        if isinstance(inner_model, PeftModel):
            # Save LoRA adapter weights only
            if dist.get_rank() == 0:
                state_dict = get_peft_model_state_dict(inner_model)
                inner_model.save_pretrained(output_dir, state_dict=state_dict)
                logger.info(f"Saved LoRA adapter to {output_dir}")
        else:
            # Save full model weights
            if dist.get_rank() == 0:
                inner_model.save_pretrained(output_dir, safe_serialization=True)
                logger.info(f"Saved model to {output_dir}")

        if dist.get_rank() == 0:
            tokenizer.save_pretrained(output_dir)
            logger.info(f"Saved tokenizer to {output_dir}")

    def save_ckpt(
        self,
        model,
        ckpt_path: str,
        tag: str,
        max_ckpt_num: int = 3,
        max_ckpt_mem: int = int(1e8),
        client_states: Optional[dict] = None,
    ) -> None:
        """Save a DeepSpeed checkpoint for training recovery.

        Args:
            model: The DeepSpeed engine to checkpoint.
            ckpt_path: Base directory for checkpoints.
            tag: Checkpoint tag (e.g., "global_step100").
            max_ckpt_num: Maximum number of checkpoints to keep.
            max_ckpt_mem: Maximum total checkpoint memory.
            client_states: Additional state to save (e.g., consumed_samples).
        """
        model.save_checkpoint(ckpt_path, tag=tag, client_state=client_states or {})
        logger.info(f"Saved checkpoint: {ckpt_path}/{tag}")

    def load_ckpt(
        self,
        model,
        ckpt_path: str,
    ) -> tuple:
        """Load a DeepSpeed checkpoint.

        Args:
            model: The DeepSpeed engine to load into.
            ckpt_path: Path to the checkpoint directory.

        Returns:
            Tuple of (tag, client_states).
        """
        _, client_states = model.load_checkpoint(ckpt_path)
        logger.info(f"Loaded checkpoint from {ckpt_path}")
        return _, client_states

    def all_reduce(self, data: dict) -> dict:
        """All-reduce a dictionary of scalar metrics across workers.

        Args:
            data: Dictionary mapping metric names to values.

        Returns:
            Dictionary with reduced (averaged) values.
        """
        result = {}
        for k, v in data.items():
            t = torch.tensor(v, device=torch.cuda.current_device())
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            result[k] = (t / self.world_size).item()
        return result

    def is_rank_0(self) -> bool:
        """Check if this is the primary (rank 0) process."""
        return dist.get_rank() == 0

    def print(self, *args, **kwargs) -> None:
        """Print only on rank 0."""
        if self.is_rank_0():
            print(*args, **kwargs)


def get_strategy(args: Namespace) -> DeepSpeedStrategy:
    """Create a DeepSpeedStrategy from parsed CLI arguments.

    Args:
        args: Parsed argument namespace containing training configuration.

    Returns:
        Configured DeepSpeedStrategy instance.
    """
    strategy = DeepSpeedStrategy(
        seed=getattr(args, "seed", 42),
        full_determinism=getattr(args, "full_determinism", False),
        max_norm=getattr(args, "max_norm", 1.0),
        micro_train_batch_size=getattr(args, "micro_train_batch_size", 1),
        train_batch_size=getattr(args, "train_batch_size", 128),
        zero_stage=args.zero_stage,
        args=args,
    )
    return strategy
