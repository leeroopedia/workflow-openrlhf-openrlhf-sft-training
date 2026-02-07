# OpenRLHF SFT Training

> Supervised fine-tuning of large language models on instruction-response datasets using DeepSpeed distributed training.

## Overview

### What is this?

This workflow fine-tunes a pretrained language model so it learns to follow instructions. You provide a dataset of instruction-response pairs (e.g., "Summarize this article" -> summary), and the model learns to generate appropriate responses. This is the standard first step in the RLHF (Reinforcement Learning from Human Feedback) pipeline.

### Why use this?

Base language models are trained to predict the next word, but they don't inherently follow instructions well. SFT bridges that gap by training the model on curated instruction-response examples. Without it, you'd need to rely on expensive few-shot prompting or deal with unreliable outputs from a base model. This implementation handles the distributed training complexity (multi-GPU, memory optimization, mixed precision) so you can focus on your data and hyperparameters.

### When to use this?

Use this workflow when you have:
- A pretrained base model (e.g., Llama 3, Mistral) that you want to make instruction-following
- An instruction-response dataset in a supported format
- Access to one or more GPUs with enough VRAM (or LoRA for smaller GPUs)

**Example use cases:**
- Fine-tune Llama 3 8B on OpenOrca for general instruction following
- Adapt a base model to a domain-specific task (medical QA, code generation)
- Create an SFT model as the starting point for reward model training or RLHF
- Use LoRA/QLoRA to fine-tune 70B+ models on consumer GPUs

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.8+ with compatible NVIDIA GPU(s)
- At least 24GB VRAM for 7-8B models (full fine-tuning) or 8GB with LoRA

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openrlhf-openrlhf-sft-training.git
cd workflow-openrlhf-openrlhf-sft-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Single GPU training with default config
deepspeed scripts/train.py \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --dataset Open-Orca/OpenOrca \
    --input_key question \
    --output_key response \
    --max_epochs 1 \
    --save_path ./checkpoint/llama3-8b-sft

# Multi-GPU training
deepspeed --num_gpus 4 scripts/train.py --config config/default.yaml

# LoRA fine-tuning (lower memory)
deepspeed scripts/train.py --config config/experiments/llama3_8b_lora.yaml
```

---

## Project Structure

```
workflow-openrlhf-openrlhf-sft-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Default hyperparameters
│   └── experiments/
│       └── llama3_8b_lora.yaml     # LoRA experiment config
├── src/
│   ├── data/
│   │   ├── dataset.py              # SFTDataset with loss masking
│   │   └── transforms.py           # Data loading and blending
│   ├── models/
│   │   ├── actor.py                # Actor model wrapper (LoRA, QLoRA)
│   │   └── loss.py                 # SFT masked loss function
│   ├── training/
│   │   ├── trainer.py              # SFT training loop
│   │   └── callbacks.py            # Training callbacks
│   └── utils/
│       ├── distributed.py          # DeepSpeed strategy and config
│       └── helpers.py              # Tokenizer, padding, config utils
├── scripts/
│   └── train.py                    # Main training entry point
└── tests/
    ├── test_loss.py                # Loss function tests
    └── test_transforms.py          # Data transform tests
```

**Why this structure?** The code is organized by responsibility following standard ML training conventions. The `src/` directory separates data loading, model definition, training logic, and utilities into independent modules. Configuration lives in YAML files under `config/`, making it easy to reproduce experiments. The `scripts/` directory provides the CLI entry point that wires everything together.

---

## Configuration

Training parameters can be set via YAML config files, CLI arguments, or both. CLI arguments override config file values.

```bash
# Use a config file
deepspeed scripts/train.py --config config/default.yaml

# Override specific parameters
deepspeed scripts/train.py --config config/default.yaml --learning_rate 2e-6 --max_epochs 3
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--pretrain` | HuggingFace model ID or local path | Required |
| `--dataset` | Training dataset path(s), comma-separated | Required |
| `--max_len` | Maximum sequence length in tokens | `2048` |
| `--max_epochs` | Number of training epochs | `2` |
| `--learning_rate` | Peak learning rate | `5e-6` |
| `--train_batch_size` | Global batch size across all GPUs | `128` |
| `--micro_train_batch_size` | Per-GPU batch size | `8` |
| `--zero_stage` | DeepSpeed ZeRO stage (2 or 3) | `2` |
| `--lora_rank` | LoRA rank (0 = full fine-tuning) | `0` |
| `--gradient_checkpointing` | Enable gradient checkpointing | `False` |
| `--packing_samples` | Pack short samples into one sequence | `False` |
| `--save_path` | Output directory for trained model | `./checkpoint/sft-model` |

---

## Detailed Usage

### Step-by-Step Guide

The training pipeline follows six steps:

1. **Configure Distributed Strategy** - Initialize DeepSpeed with ZeRO-2/3 parallelism, set precision (bf16), and compute gradient accumulation steps.

2. **Load Pretrained Model** - Load a HuggingFace model with optional LoRA adapters and flash attention. Supports QLoRA (4-bit quantization) for memory-constrained setups.

3. **Prepare Tokenizer and Dataset** - Load and blend datasets, tokenize instruction-response pairs, and create loss masks that exclude prompt tokens from the training loss.

4. **Setup Optimizer and Scheduler** - Configure AdamW with cosine learning rate schedule and warmup.

5. **Train the Model** - Run the SFT training loop with gradient accumulation, periodic evaluation, and checkpoint saving.

6. **Save Model Checkpoint** - Save the final model weights in HuggingFace format (or LoRA adapter weights).

### LoRA Fine-Tuning

LoRA reduces trainable parameters by orders of magnitude, enabling fine-tuning of large models on limited hardware:

```bash
deepspeed scripts/train.py \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --dataset Open-Orca/OpenOrca \
    --input_key question \
    --output_key response \
    --lora_rank 64 \
    --lora_alpha 64 \
    --gradient_checkpointing \
    --zero_stage 2
```

For extreme memory savings, add QLoRA (4-bit quantization):

```bash
deepspeed scripts/train.py \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --dataset Open-Orca/OpenOrca \
    --input_key question \
    --output_key response \
    --lora_rank 64 \
    --lora_alpha 64 \
    --load_in_4bit \
    --gradient_checkpointing
```

### Multi-Turn Conversations

For multi-turn dialogue datasets, enable chat template processing:

```bash
deepspeed scripts/train.py \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --dataset your-multiturn-dataset \
    --input_key messages \
    --apply_chat_template \
    --multiturn
```

### Dataset Blending

Mix multiple datasets with probability-weighted sampling:

```bash
deepspeed scripts/train.py \
    --pretrain meta-llama/Meta-Llama-3-8B \
    --dataset "dataset_a,dataset_b,dataset_c" \
    --dataset_probs "0.5,0.3,0.2"
```

### Logging

Enable Weights & Biases or TensorBoard logging:

```bash
# W&B
deepspeed scripts/train.py --config config/default.yaml --use_wandb YOUR_WANDB_KEY

# TensorBoard
deepspeed scripts/train.py --config config/default.yaml --use_tensorboard ./logs
tensorboard --logdir ./logs
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows PEP 8 conventions. Modules include docstrings explaining their purpose and public API.

---

## References

- [OpenRLHF Repository](https://github.com/OpenRLHF/OpenRLHF) - Original implementation
- [DeepSpeed Documentation](https://www.deepspeed.ai/docs/) - Distributed training framework
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) - Model and tokenizer loading
- [LoRA Paper](https://arxiv.org/abs/2106.09685) - Low-Rank Adaptation of Large Language Models
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) - Efficient Fine-Tuning of Quantized LLMs

---

## License

This project is based on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), which is released under the Apache 2.0 License.
