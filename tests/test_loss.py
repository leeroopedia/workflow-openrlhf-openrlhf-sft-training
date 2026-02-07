"""Tests for SFT loss functions."""

import torch
import pytest

from src.models.loss import SFTLoss, masked_mean


class TestMaskedMean:
    def test_full_mask(self):
        tensor = torch.tensor([1.0, 2.0, 3.0])
        mask = torch.tensor([1.0, 1.0, 1.0])
        result = masked_mean(tensor, mask, dim=None)
        assert torch.isclose(result, torch.tensor(2.0))

    def test_partial_mask(self):
        tensor = torch.tensor([1.0, 2.0, 3.0])
        mask = torch.tensor([1.0, 0.0, 1.0])
        result = masked_mean(tensor, mask, dim=None)
        assert torch.isclose(result, torch.tensor(2.0))

    def test_zero_mask(self):
        tensor = torch.tensor([1.0, 2.0, 3.0])
        mask = torch.tensor([0.0, 0.0, 0.0])
        result = masked_mean(tensor, mask, dim=None)
        assert torch.isclose(result, torch.tensor(0.0))

    def test_dim_reduction(self):
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
        result = masked_mean(tensor, mask, dim=-1)
        assert result.shape == (2,)
        assert torch.isclose(result[0], torch.tensor(1.5))
        assert torch.isclose(result[1], torch.tensor(3.0))


class TestSFTLoss:
    def test_basic_loss(self):
        loss_fn = SFTLoss(token_level_loss=True)
        logps = torch.tensor([[0.5, 0.8, 0.3, 0.9]])
        mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
        loss = loss_fn(logps, mask)
        expected = -(0.8 + 0.3) / 2
        assert torch.isclose(loss, torch.tensor(expected))

    def test_sequence_level_loss(self):
        loss_fn = SFTLoss(token_level_loss=False)
        logps = torch.tensor([[0.5, 0.8, 0.3]])
        mask = torch.tensor([[1.0, 1.0, 1.0]])
        loss = loss_fn(logps, mask)
        expected = -(0.5 + 0.8 + 0.3) / 3
        assert torch.isclose(loss, torch.tensor(expected))

    def test_loss_is_positive_for_typical_logps(self):
        loss_fn = SFTLoss()
        # Typical log probs are negative
        logps = torch.tensor([[-2.5, -1.8, -3.3, -0.9]])
        mask = torch.tensor([[0.0, 1.0, 1.0, 1.0]])
        loss = loss_fn(logps, mask)
        assert loss.item() > 0
