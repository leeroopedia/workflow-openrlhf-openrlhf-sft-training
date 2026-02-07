"""Loss functions for SFT training.

Implements masked mean loss computation for supervised fine-tuning,
where the loss is only computed on response tokens (masked by the
loss mask from the SFT dataset).
"""

import torch
import torch.nn as nn


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int = None,
) -> torch.Tensor:
    """Compute the mean of a tensor, considering only masked positions.

    Args:
        tensor: Input tensor.
        mask: Binary mask (1 = include, 0 = exclude).
        dim: Dimension to reduce. None reduces all dimensions.

    Returns:
        Masked mean value.
    """
    if dim is not None:
        return (tensor * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1)
    else:
        return (tensor * mask).sum() / mask.sum().clamp(min=1)


class SFTLoss(nn.Module):
    """Supervised fine-tuning loss with loss masking.

    Computes the negative log-likelihood loss only on tokens indicated
    by the loss mask. This ensures the model is trained to predict
    response tokens, not prompt tokens.

    Args:
        token_level_loss: If True, average loss over individual tokens.
            If False, average per-sequence losses then take the mean.
    """

    def __init__(self, token_level_loss: bool = True):
        super().__init__()
        self.token_level_loss = token_level_loss

    def forward(
        self,
        per_token_logps: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked SFT loss.

        Args:
            per_token_logps: Per-token log probabilities from the model,
                shape (batch, seq_len).
            loss_mask: Binary mask indicating which tokens to include
                in the loss, shape (batch, seq_len).

        Returns:
            Scalar loss value.
        """
        if self.token_level_loss:
            loss = masked_mean(-per_token_logps, loss_mask, dim=None)
        else:
            loss = masked_mean(-per_token_logps, loss_mask, dim=-1).mean()
        return loss
