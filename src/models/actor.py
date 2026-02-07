"""Actor model wrapper for causal language models.

Wraps a HuggingFace AutoModelForCausalLM with optional LoRA adapters
and quantization support. Handles model loading, LoRA configuration,
and forward passes that return per-token log probabilities.
"""

import logging
from typing import Optional

import deepspeed
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from transformers.integrations.deepspeed import HfDeepSpeedConfig

logger = logging.getLogger(__name__)


def log_probs_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute per-token log probabilities from logits.

    Args:
        logits: Model output logits of shape (batch, seq_len, vocab_size).
        labels: Token IDs to compute log probs for, shape (batch, seq_len).
        temperature: Temperature scaling factor.

    Returns:
        Per-token log probabilities of shape (batch, seq_len).
    """
    log_probs = torch.log_softmax(logits / temperature, dim=-1)
    per_token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return per_token_log_probs


class Actor(nn.Module):
    """Actor model for SFT and RLHF training.

    Wraps a causal language model with optional LoRA adapters and 4-bit
    quantization. Provides a forward method that returns per-token log
    probabilities suitable for SFT loss computation.

    Args:
        pretrain_or_model: HuggingFace model ID, local path, or nn.Module instance.
        attn_implementation: Attention mechanism (e.g., "flash_attention_2", "eager").
        param_dtype: Model precision ("bf16" or "fp16").
        load_in_4bit: Enable 4-bit quantization (QLoRA).
        lora_rank: LoRA rank. Set to 0 to disable LoRA.
        lora_alpha: LoRA alpha scaling parameter.
        lora_dropout: Dropout rate for LoRA layers.
        target_modules: Target modules for LoRA (e.g., "all-linear").
        ds_config: DeepSpeed config dict for ZeRO-3 initialization.
        device_map: Device mapping for model loading.
        packing_samples: Whether sample packing is enabled.
        temperature: Softmax temperature for log probability computation.
        use_liger_kernel: Whether to use Liger Kernel optimizations.
    """

    def __init__(
        self,
        pretrain_or_model,
        attn_implementation: str = "flash_attention_2",
        param_dtype: str = "bf16",
        load_in_4bit: bool = False,
        lora_rank: int = 0,
        lora_alpha: int = 16,
        lora_dropout: float = 0,
        target_modules=None,
        ds_config: Optional[dict] = None,
        device_map=None,
        packing_samples: bool = False,
        temperature: float = 1.0,
        use_liger_kernel: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.packing_samples = packing_samples

        if isinstance(pretrain_or_model, str):
            logger.info(f"Loading model from: {pretrain_or_model}")

            # DeepSpeed ZeRO-3 initialization
            if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
                dschf = HfDeepSpeedConfig(ds_config)
            else:
                dschf = None

            # Determine torch dtype
            torch_dtype = torch.bfloat16 if param_dtype == "bf16" else torch.float16

            # 4-bit quantization config (QLoRA)
            nf4_config = None
            if load_in_4bit:
                assert param_dtype == "bf16", "QLoRA requires bf16 compute dtype"
                nf4_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )

            # Model class selection
            if use_liger_kernel:
                from liger_kernel.transformers import AutoLigerKernelForCausalLM
                model_class = AutoLigerKernelForCausalLM
            else:
                model_class = AutoModelForCausalLM

            self.model = model_class.from_pretrained(
                pretrain_or_model,
                trust_remote_code=True,
                attn_implementation=attn_implementation,
                quantization_config=nf4_config,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )

            # LoRA adapter
            if lora_rank > 0:
                logger.info(f"Applying LoRA with rank={lora_rank}, alpha={lora_alpha}")
                self.model.enable_input_require_grads()
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    target_modules=target_modules,
                    lora_dropout=lora_dropout,
                    bias="none",
                )
                self.model = get_peft_model(self.model, lora_config)

                if load_in_4bit:
                    for name, module in self.model.named_modules():
                        if isinstance(module, LoraLayer):
                            module = module.to(torch.bfloat16)
                        if "norm" in name:
                            module = module.to(torch.float32)
                        if "lm_head" in name or "embed_tokens" in name:
                            if hasattr(module, "weight"):
                                module = module.to(torch.bfloat16)

            # MoE balancing loss support
            model_config = self.model.config.to_dict()
            if "output_router_logits" in model_config:
                logger.info("Enabling MoE router logits output")
                self.model.config.output_router_logits = True
                for m in self.model.modules():
                    if "SparseMoeBlock" in m.__class__.__name__:
                        deepspeed.utils.set_z3_leaf_modules(self.model, [m.__class__])
                        break

            self.model.config.use_cache = False
        else:
            self.model = pretrain_or_model

    def forward(
        self,
        sequences: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_output: bool = False,
        return_logprobs: bool = False,
        ring_attn_group=None,
    ) -> torch.Tensor:
        """Forward pass returning per-token log probabilities.

        Args:
            sequences: Input token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len).
            return_output: Whether to return the full model output.
            return_logprobs: Whether to return per-token log probs.
            ring_attn_group: Ring attention process group (if used).

        Returns:
            Per-token log probabilities, or tuple of (log_probs, output).
        """
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        rolled_sequences = torch.roll(sequences, shifts=-1, dims=1)

        output = self.model(sequences, attention_mask=attention_mask, position_ids=position_ids)
        output["logits"] = output["logits"].to(torch.float32)

        if not return_logprobs:
            assert return_output
            return output

        log_probs = log_probs_from_logits(
            output["logits"], rolled_sequences, temperature=self.temperature
        )
        log_probs = log_probs[:, :-1]

        if return_output:
            return log_probs, output
        return log_probs

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for memory-efficient training."""
        if gradient_checkpointing_kwargs is None:
            gradient_checkpointing_kwargs = {"use_reentrant": False}
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.model.gradient_checkpointing_disable()

    def print_trainable_parameters(self):
        """Print summary of trainable parameters (useful for LoRA)."""
        self.model.print_trainable_parameters()
