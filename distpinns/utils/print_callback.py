from __future__ import annotations

import time
from typing import Dict, Iterable, Mapping, Tuple

import pytorch_lightning as pl
import torch
import torch.distributed as dist


class CustomPrintCallback(pl.Callback):
    """Lightweight progress reporting that prints aggregated metrics every N epochs."""

    DEFAULT_METRICS: Tuple[str, ...] = (
        "train_loss",
        "loss_obs",
        "loss_equ",
        "loss_ghost_u",
        "loss_ghost_p",
        "loss_ghost_p_s",
        "loss_ghost_p_t",
        "loss_ghost_r",
        "val_loss",
    )

    def __init__(self, print_every_n: int = 10, extra_metrics: Iterable[str] | None = None) -> None:
        super().__init__()
        self.print_every_n = max(int(print_every_n), 1)
        self.extra_metrics = tuple(extra_metrics or ())
        self._start_time: float | None = None

    # ---------------------------------------------------------------
    # Lightning hooks
    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:  # noqa: D401
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        self._start_time = time.time()

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:  # noqa: D401
        epoch = trainer.current_epoch + 1
        total_epochs = trainer.max_epochs or epoch
        if epoch % self.print_every_n != 0:
            return

        elapsed = self._elapsed_time()
        eta = self._eta_time(epoch, total_epochs, elapsed)
        elapsed_str = self._format_duration(elapsed)
        eta_str = self._format_duration(eta)
        rank = self._get_rank(trainer)

        metrics = self._gather_metrics(trainer.callback_metrics)
        metrics_str = ", ".join(f"{name}: {value:.2e}" for name, value in metrics.items())
        lr = self._get_learning_rate(trainer)
        if lr is not None:
            metrics_str = f"lr: {lr:.2e}, " + metrics_str

        print(  # noqa: T201
            f"[Rank {rank}][Epoch {epoch}/{total_epochs}] "
            f"Elapsed: {elapsed_str} | ETA: {eta_str} | {metrics_str}"
        )

    # ---------------------------------------------------------------
    # Helpers
    def _elapsed_time(self) -> float:
        if self._start_time is None:
            return 0.0
        return max(time.time() - self._start_time, 0.0)

    def _eta_time(self, epoch: int, total_epochs: int, elapsed: float) -> float:
        if epoch <= 0 or total_epochs <= 0:
            return 0.0
        progress = epoch / total_epochs
        if progress <= 0.0:
            return 0.0
        total_estimated = elapsed / progress
        return max(total_estimated - elapsed, 0.0)

    def _gather_metrics(self, metric_dict: Mapping[str, torch.Tensor | float]) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for name in (*self.DEFAULT_METRICS, *self.extra_metrics):
            if name not in metric_dict:
                continue
            value = metric_dict[name]
            if isinstance(value, torch.Tensor):
                value = value.item()
            metrics[name] = float(value)
        return metrics

    @staticmethod
    def _get_learning_rate(trainer: pl.Trainer) -> float | None:
        optimizers = getattr(trainer, "optimizers", None)
        if not optimizers:
            return None
        optimizer = optimizers[0]
        param_groups = getattr(optimizer, "param_groups", [])
        if not param_groups:
            return None
        lr = param_groups[0].get("lr")
        if lr is None:
            return None
        return float(lr)

    @staticmethod
    def _format_duration(duration: float) -> str:
        seconds = int(duration)
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    @staticmethod
    def _get_rank(trainer: pl.Trainer) -> int:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return getattr(trainer, "global_rank", 0)


__all__ = ["CustomPrintCallback"]
