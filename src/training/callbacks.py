"""Training callbacks for monitoring and customization.

Provides callback hooks that can be attached to the SFT trainer
for custom behavior at various points in the training loop.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class TrainingCallback:
    """Base class for training callbacks.

    Override any method to add custom behavior at that point in training.
    """

    def on_train_begin(self, args, **kwargs) -> None:
        """Called at the start of training."""
        pass

    def on_train_end(self, args, **kwargs) -> None:
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, epoch: int, **kwargs) -> None:
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, epoch: int, **kwargs) -> None:
        """Called at the end of each epoch."""
        pass

    def on_step_end(self, step: int, logs: Optional[dict] = None, **kwargs) -> None:
        """Called at the end of each training step."""
        pass

    def on_evaluate(self, step: int, metrics: Optional[dict] = None, **kwargs) -> None:
        """Called after evaluation."""
        pass

    def on_save(self, step: int, output_dir: str, **kwargs) -> None:
        """Called after saving a checkpoint."""
        pass


class EarlyStoppingCallback(TrainingCallback):
    """Stop training when evaluation loss stops improving.

    Args:
        patience: Number of evaluations without improvement before stopping.
        min_delta: Minimum change in loss to qualify as an improvement.
    """

    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.wait = 0
        self.should_stop = False

    def on_evaluate(self, step: int, metrics: Optional[dict] = None, **kwargs) -> None:
        if metrics is None:
            return
        eval_loss = metrics.get("eval gpt_loss", float("inf"))
        if eval_loss < self.best_loss - self.min_delta:
            self.best_loss = eval_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                logger.info(
                    f"Early stopping at step {step}: no improvement for "
                    f"{self.patience} evaluations (best loss: {self.best_loss:.4f})"
                )
                self.should_stop = True


class LoggingCallback(TrainingCallback):
    """Log training metrics at a configurable frequency.

    Args:
        log_every_n_steps: How often to log (in global steps).
    """

    def __init__(self, log_every_n_steps: int = 10):
        self.log_every_n_steps = log_every_n_steps

    def on_step_end(self, step: int, logs: Optional[dict] = None, **kwargs) -> None:
        if step % self.log_every_n_steps == 0 and logs:
            metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in logs.items())
            logger.info(f"Step {step} | {metrics_str}")
