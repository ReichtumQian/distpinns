from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset


class FullBatchDataset(Dataset):
    """Dataset placeholder that returns a single dummy sample."""

    def __len__(self) -> int:  # type: ignore[override]
        return 1

    def __getitem__(self, index: int) -> torch.Tensor:  # type: ignore[override]
        return torch.zeros(1)


def build_full_batch_dataloader() -> DataLoader:
    """Return a DataLoader that yields a dummy batch once per epoch."""
    dataset = FullBatchDataset()
    return DataLoader(dataset, batch_size=1)


def init_distributed_if_needed(backend: Optional[str] = None) -> bool:
    """Initialize torch.distributed when launched via torchrun."""
    if not dist.is_available():
        return False
    if dist.is_initialized():
        return True
    if "WORLD_SIZE" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return False
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, init_method="env://")
    return True


def distributed_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_world_info() -> Tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def save_rank_history(
    output_dir: Path,
    prefix: str,
    rank: int,
    history: Mapping[str, Sequence[float]],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{prefix}{rank}.pt"
    payload = {key: list(values) for key, values in history.items()}
    torch.save(payload, path)
    return path


def load_and_aggregate_histories(
    output_dir: Path,
    prefix: str,
    world_size: int,
) -> Dict[str, list]:
    """Load per-rank loss histories and return their mean curve (aligned by minimum length)."""
    histories = []
    for rank in range(world_size):
        path = output_dir / f"{prefix}{rank}.pt"
        if path.exists():
            histories.append(torch.load(path))
    if not histories:
        return {}
    keys = set().union(*(hist.keys() for hist in histories))
    aggregated: Dict[str, list] = {}
    for key in keys:
        series_lists = [hist.get(key, []) for hist in histories if key in hist]
        if not series_lists:
            aggregated[key] = []
            continue
        min_len = min(len(seq) for seq in series_lists)
        if min_len == 0:
            aggregated[key] = []
            continue
        trimmed = torch.stack(
            [torch.tensor(seq[:min_len], dtype=torch.float32) for seq in series_lists],
            dim=0,
        )
        aggregated[key] = trimmed.mean(dim=0).tolist()
    return aggregated


def resolve_per_rank_batch_size(global_batch_size: int, world_size: int) -> int:
    """Convert a global batch size to a per-rank batch size.

    The per-rank batch size is defined as ``global_batch_size // world_size`` with
    a minimum value of 1.
    """
    if world_size <= 0:
        raise ValueError("world_size must be positive.")
    return max(int(global_batch_size) // int(world_size), 1)
