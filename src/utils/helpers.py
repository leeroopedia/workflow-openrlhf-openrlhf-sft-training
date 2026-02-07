"""Helper utilities for tokenizer loading, padding, and config management."""

import logging
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def get_tokenizer(
    pretrain: str,
    model=None,
    padding_side: str = "left",
    use_fast: bool = True,
) -> AutoTokenizer:
    """Load and configure a tokenizer for SFT training.

    Args:
        pretrain: HuggingFace model ID or local path.
        model: Optional model to update pad token config on.
        padding_side: Padding side ("left" or "right").
        use_fast: Whether to use the fast tokenizer implementation.

    Returns:
        Configured AutoTokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        pretrain, trust_remote_code=True, use_fast=use_fast
    )
    tokenizer.padding_side = padding_side

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        if model is not None:
            model.config.pad_token_id = tokenizer.pad_token_id

    return tokenizer


def zero_pad_sequences(
    sequences: List[torch.Tensor],
    side: str = "left",
    value: int = 0,
) -> torch.Tensor:
    """Pad a list of tensors to the same length.

    Args:
        sequences: List of tensors to pad.
        side: Which side to pad ("left" or "right").
        value: Padding value.

    Returns:
        Concatenated padded tensor.
    """
    assert side in ("left", "right")
    max_len = max(seq.size(-1) for seq in sequences)
    padded = []
    for seq in sequences:
        pad_len = max_len - seq.size(-1)
        padding = (pad_len, 0) if side == "left" else (0, pad_len)
        padded.append(F.pad(seq, padding, value=value))
    return torch.cat(padded, dim=0)


def load_config(config_path: str) -> dict:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config
