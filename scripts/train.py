#!/usr/bin/env python3
"""
SFT Training - Supervised Fine-Tuning of Large Language Models

Train a pretrained language model on instruction-response datasets using
DeepSpeed distributed training. Supports LoRA/QLoRA for parameter-efficient
fine-tuning and flash attention for training speed.

Usage:
    # Basic training with default config
    deepspeed scripts/train.py --config config/default.yaml

    # Override config parameters via CLI
    deepspeed scripts/train.py \\
        --pretrain meta-llama/Meta-Llama-3-8B \\
        --dataset Open-Orca/OpenOrca \\
        --input_key question \\
        --output_key response \\
        --max_epochs 1 \\
        --learning_rate 5e-6

    # LoRA fine-tuning
    deepspeed scripts/train.py --config config/experiments/llama3_8b_lora.yaml

    # Multi-GPU with DeepSpeed
    deepspeed --num_gpus 4 scripts/train.py --config config/default.yaml

    # Show all options
    python scripts/train.py --help
"""

import argparse
import math
import os
import sys
import logging
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from transformers.trainer import get_scheduler

from src.data import SFTDataset
from src.data.transforms import blend_datasets
from src.models import Actor
from src.training import SFTTrainer
from src.utils.distributed import get_strategy
from src.utils.helpers import get_tokenizer, load_config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def train(args: argparse.Namespace) -> None:
    """Execute the SFT training pipeline.

    Steps:
        1. Configure distributed strategy (DeepSpeed)
        2. Load pretrained model (with optional LoRA)
        3. Prepare tokenizer and dataset
        4. Setup optimizer and scheduler
        5. Train the model
        6. Save model checkpoint

    Args:
        args: Parsed CLI arguments.
    """
    # Step 1: Configure distributed strategy
    logger.info("Step 1/6: Configuring distributed strategy...")
    strategy = get_strategy(args)
    strategy.setup_distributed()

    # Step 2: Load pretrained model
    logger.info(f"Step 2/6: Loading model from {args.pretrain}...")
    model = Actor(
        args.pretrain,
        attn_implementation=args.attn_implementation,
        param_dtype=args.param_dtype,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lora_dropout=args.lora_dropout,
        ds_config=strategy.get_ds_train_config(is_actor=True),
        packing_samples=args.packing_samples,
        use_liger_kernel=args.use_liger_kernel,
    )

    # Configure tokenizer
    tokenizer = get_tokenizer(
        args.pretrain, model.model, "right",
        use_fast=not args.disable_fast_tokenizer,
    )
    strategy.print(model)

    # Enable gradient checkpointing
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": args.gradient_checkpointing_use_reentrant
            }
        )

    # Step 3: Prepare tokenizer and dataset
    logger.info("Step 3/6: Preparing dataset...")
    optim = strategy.create_optimizer(
        model,
        lr=args.learning_rate,
        betas=tuple(args.adam_betas),
        weight_decay=args.l2,
    )

    train_data = blend_datasets(
        args.dataset,
        args.dataset_probs,
        seed=args.seed,
        max_count=args.max_samples,
        dataset_split=args.dataset_split,
        log_fn=strategy.print,
    )
    train_data = train_data.select(range(min(args.max_samples, len(train_data))))

    train_dataset = SFTDataset(
        train_data,
        tokenizer,
        args.max_len,
        pretrain_mode=args.pretrain_mode,
        input_template=args.input_template,
        input_key=args.input_key,
        output_key=args.output_key,
        apply_chat_template=args.apply_chat_template,
        tokenizer_chat_template=args.tokenizer_chat_template,
        multiturn=args.multiturn,
    )

    train_dataloader = strategy.setup_dataloader(
        train_dataset,
        args.micro_train_batch_size,
        True,
        True,
        train_dataset.collate_fn,
    )

    eval_dataloader = None
    if args.eval_dataset:
        eval_data = blend_datasets(
            args.eval_dataset,
            None,
            seed=args.seed,
            dataset_split=args.eval_split,
            log_fn=strategy.print,
        )
        eval_dataset = SFTDataset(
            eval_data,
            tokenizer,
            args.max_len,
            pretrain_mode=args.pretrain_mode,
            input_template=args.input_template,
            input_key=args.input_key,
            output_key=args.output_key,
            apply_chat_template=args.apply_chat_template,
            tokenizer_chat_template=args.tokenizer_chat_template,
            multiturn=args.multiturn,
        )
        eval_dataloader = strategy.setup_dataloader(
            eval_dataset,
            args.micro_train_batch_size,
            True,
            False,
            eval_dataset.collate_fn,
        )

    # Step 4: Setup optimizer and scheduler
    logger.info("Step 4/6: Setting up optimizer and scheduler...")
    num_update_steps_per_epoch = len(train_dataset) // args.train_batch_size
    max_steps = math.ceil(args.max_epochs * num_update_steps_per_epoch)

    scheduler = get_scheduler(
        args.lr_scheduler,
        optim,
        num_warmup_steps=math.ceil(max_steps * args.lr_warmup_ratio),
        num_training_steps=max_steps,
        scheduler_specific_kwargs={"min_lr": args.learning_rate * 0.1},
    )

    # Prepare models with DeepSpeed
    (model, optim, scheduler) = strategy.prepare((model, optim, scheduler))

    # Load checkpoint if requested
    consumed_samples = 0
    if args.load_checkpoint and os.path.exists(args.ckpt_path):
        _, states = strategy.load_ckpt(model.model, args.ckpt_path)
        consumed_samples = states["consumed_samples"]
        strategy.print(f"Loaded checkpoint: {args.ckpt_path}, consumed_samples: {consumed_samples}")

    os.makedirs(args.save_path, exist_ok=True)

    # Step 5: Train the model
    logger.info("Step 5/6: Starting training...")
    trainer = SFTTrainer(
        model=model,
        strategy=strategy,
        optim=optim,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        scheduler=scheduler,
        max_norm=args.max_norm,
        pretrain_mode=args.pretrain_mode,
        batch_size=args.train_batch_size,
        max_epochs=args.max_epochs,
        tokenizer=tokenizer,
        save_hf_ckpt=args.save_hf_ckpt,
        disable_ds_ckpt=args.disable_ds_ckpt,
    )

    trainer.fit(args, consumed_samples, num_update_steps_per_epoch)

    # Step 6: Save model checkpoint
    logger.info(f"Step 6/6: Saving model to {args.save_path}...")
    strategy.save_model(model, tokenizer, args.save_path)
    logger.info("Training completed successfully!")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments with optional YAML config file."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")

    # Checkpoint
    parser.add_argument("--save_path", type=str, default="./checkpoint/sft-model")
    parser.add_argument("--save_steps", type=int, default=-1)
    parser.add_argument("--save_hf_ckpt", action="store_true", default=False)
    parser.add_argument("--disable_ds_ckpt", action="store_true", default=False)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=-1)
    parser.add_argument("--ckpt_path", type=str, default="./ckpt/checkpoints_sft")
    parser.add_argument("--max_ckpt_num", type=int, default=3)
    parser.add_argument("--max_ckpt_mem", type=int, default=int(1e8))
    parser.add_argument("--load_checkpoint", action="store_true", default=False)

    # DeepSpeed
    parser.add_argument("--micro_train_batch_size", type=int, default=8, help="Batch size per GPU")
    parser.add_argument("--train_batch_size", type=int, default=128, help="Global training batch size")
    parser.add_argument("--max_norm", type=float, default=1.0, help="Gradient clipping max norm")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full_determinism", action="store_true", default=False)
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for DeepSpeed")
    parser.add_argument("--zero_stage", type=int, default=2, help="DeepSpeed ZeRO stage (2 or 3)")
    parser.add_argument("--param_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--adam_offload", action="store_true", default=False, help="Offload Adam to CPU")
    parser.add_argument(
        "--attn_implementation", type=str, default="flash_attention_2",
        help="Attention implementation (eager, flash_attention_2, etc.)",
    )
    parser.add_argument("--use_liger_kernel", action="store_true", default=False)
    parser.add_argument("--grad_accum_dtype", type=str, default=None)
    parser.add_argument("--overlap_comm", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing_use_reentrant", action="store_true", default=False)
    parser.add_argument("--disable_fast_tokenizer", action="store_true", default=False)

    # SFT
    parser.add_argument("--max_epochs", type=int, default=2)
    parser.add_argument("--aux_loss_coef", type=float, default=0, help="MoE auxiliary loss coefficient")
    parser.add_argument("--pretrain", type=str, default=None, help="Pretrained model name or path")
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.03)
    parser.add_argument("--pretrain_mode", action="store_true", default=False, help="Compute loss on all tokens")
    parser.add_argument("--lr_scheduler", type=str, default="cosine_with_min_lr")
    parser.add_argument("--l2", type=float, default=0, help="Weight decay")
    parser.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95))

    # LoRA
    parser.add_argument("--load_in_4bit", action="store_true", default=False, help="Enable QLoRA")
    parser.add_argument("--lora_rank", type=int, default=0, help="LoRA rank (0 = disabled)")
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--target_modules", type=str, nargs="*", default="all-linear")
    parser.add_argument("--lora_dropout", type=float, default=0)

    # Packing
    parser.add_argument("--packing_samples", action="store_true", default=False)

    # Dataset
    parser.add_argument("--dataset", type=str, default=None, help="Training dataset path(s), comma-separated")
    parser.add_argument("--dataset_probs", type=str, default=None, help="Sampling probabilities for datasets")
    parser.add_argument("--eval_dataset", type=str, default=None, help="Evaluation dataset path")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="train")
    parser.add_argument("--max_samples", type=int, default=1000000)
    parser.add_argument("--multiturn", action="store_true", default=False)
    parser.add_argument("--input_key", type=str, default="input")
    parser.add_argument("--output_key", type=str, default=None)
    parser.add_argument("--input_template", type=str, default="User: {}\nAssistant: ")
    parser.add_argument("--apply_chat_template", action="store_true", default=False)
    parser.add_argument("--tokenizer_chat_template", type=str, default=None)
    parser.add_argument("--max_len", type=int, default=2048, help="Maximum sequence length")

    # Ring attention
    parser.add_argument("--ring_attn_size", type=int, default=1)
    parser.add_argument("--ring_head_stride", type=int, default=1)

    # Logging
    parser.add_argument("--use_wandb", type=str, default=None, help="W&B API key")
    parser.add_argument("--wandb_org", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="openrlhf_train_sft")
    parser.add_argument(
        "--wandb_run_name", type=str,
        default="sft_%s" % datetime.now().strftime("%m%dT%H:%M"),
    )
    parser.add_argument("--use_tensorboard", type=str, default=None, help="TensorBoard log path")

    args = parser.parse_args()

    # Load YAML config and apply as defaults (CLI args override)
    if args.config:
        config = load_config(args.config)
        for key, value in config.items():
            if not hasattr(args, key) or getattr(args, key) is None:
                setattr(args, key, value)
            # For boolean flags set to False by default, the YAML can override
            elif isinstance(getattr(args, key), bool) and not getattr(args, key) and value:
                setattr(args, key, value)

    # Validation
    if args.pretrain is None:
        parser.error("--pretrain is required (model name or path)")
    if args.dataset is None:
        parser.error("--dataset is required (dataset path)")

    if args.multiturn:
        assert args.apply_chat_template, "--apply_chat_template must be enabled with --multiturn"

    if args.input_template and "{}" not in args.input_template:
        logger.warning("{} not in input_template, setting to None")
        args.input_template = None

    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
