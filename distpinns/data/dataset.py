from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .builder import PINNData


class PINNDataset(Dataset):
    """Dataset that emits vectorized batches with per-category quotas."""

    def __init__(
        self,
        pinn_data: PINNData,
        batch_obs: int,
        batch_equ: int,
        batch_ghost: int,
        *,
        mode: str = "train",
        wrap_around: bool = True,
        num_batches: Optional[int] = None,
    ) -> None:
        if mode != "train":
            raise ValueError(f"Unsupported mode: {mode}. Only 'train' is implemented.")
        if batch_obs <= 0 or batch_equ <= 0:
            raise ValueError("batch_obs and batch_equ must be positive.")
        if batch_ghost <= 0:
            raise ValueError("batch_ghost must be positive.")

        self.mode = mode
        self.batch_obs = int(batch_obs)
        self.batch_equ = int(batch_equ)
        self.batch_ghost = int(batch_ghost)
        self.wrap_around = bool(wrap_around)
        self._requested_num_batches = int(num_batches) if num_batches is not None else None

        self.obs_inputs = pinn_data.obs_train_data.inputs.detach().to("cpu")
        self.obs_targets = pinn_data.obs_train_data.targets.detach().to("cpu")
        self.equ_inputs = pinn_data.equ_data.detach().to("cpu")
        self.recv_ghost_points = {
            rank: tensor.detach().to("cpu") for rank, tensor in pinn_data.recv_ghost_layer_data_dict.items()
        }

        self.input_dim = self._infer_input_dim()
        if self.input_dim <= 0:
            raise ValueError("PINNDataset requires tensors with a positive feature dimension.")

        self.len_obs = self.obs_inputs.shape[0]
        self.len_equ = self.equ_inputs.shape[0]
        if self.len_obs == 0:
            raise ValueError("PINNDataset requires at least one observation sample. Increase num_obs_train_points.")
        if self.len_equ == 0:
            raise ValueError("PINNDataset requires at least one PDE collocation sample. Increase num_equ_points.")

        self._init_ghost_layout()
        if self.len_obs == 0 and self.len_equ == 0 and self._ghost_points_per_neighbor == 0:
            raise ValueError("PINNDataset cannot be constructed without any samples.")

        self._obs_offsets = torch.arange(self.batch_obs, dtype=torch.long)
        self._equ_offsets = torch.arange(self.batch_equ, dtype=torch.long)
        self._ghost_offsets = torch.arange(self.batch_ghost, dtype=torch.long)

        def _ceil_div(length: int, chunk: int) -> int:
            if length <= 0:
                return 0
            return int(math.ceil(length / float(chunk)))

        ghost_len = self._ghost_points_per_neighbor
        if self.wrap_around:
            batches = [
                _ceil_div(self.len_obs, self.batch_obs),
                _ceil_div(self.len_equ, self.batch_equ),
                _ceil_div(ghost_len, self.batch_ghost) if ghost_len > 0 else 0,
            ]
            self._num_batches = max(max(batches), 1)
        else:
            if self._requested_num_batches is None:
                raise ValueError("num_batches must be provided when wrap_around is disabled.")
            if self._requested_num_batches <= 0:
                raise ValueError("num_batches must be positive when wrap_around is disabled.")
            required_obs = self._requested_num_batches * self.batch_obs
            required_equ = self._requested_num_batches * self.batch_equ
            if self.len_obs < required_obs:
                raise ValueError(
                    f"Not enough observation samples for wrap_around=False: "
                    f"need {required_obs} (=num_batches*batch_obs) but have {self.len_obs}."
                )
            if self.len_equ < required_equ:
                raise ValueError(
                    f"Not enough PDE samples for wrap_around=False: "
                    f"need {required_equ} (=num_batches*batch_equ) but have {self.len_equ}."
                )
            if ghost_len > 0:
                required_ghost = self._requested_num_batches * self.batch_ghost
                if ghost_len < required_ghost:
                    raise ValueError(
                        f"Not enough ghost samples for wrap_around=False: "
                        f"need {required_ghost} (=num_batches*batch_ghost) but have {ghost_len} per neighbor."
                    )
            self._num_batches = int(self._requested_num_batches)

    def __len__(self) -> int:  # type: ignore[override]
        return self._num_batches

    def num_batches(self) -> int:
        return self._num_batches

    def __getitem__(self, batch_idx: int) -> Dict[str, torch.Tensor | Dict[int, torch.Tensor]]:  # type: ignore[override]
        if batch_idx < 0 or batch_idx >= self._num_batches:
            raise IndexError(f"batch_idx {batch_idx} out of range (num_batches={self._num_batches}).")

        sample: Dict[str, torch.Tensor | Dict[int, torch.Tensor]] = {}
        obs_indices = self._batch_indices(batch_idx, self.len_obs, self.batch_obs, self._obs_offsets)
        sample["obs_inputs"] = self.obs_inputs.index_select(0, obs_indices)
        sample["obs_targets"] = self.obs_targets.index_select(0, obs_indices)

        equ_indices = self._batch_indices(batch_idx, self.len_equ, self.batch_equ, self._equ_offsets)
        sample["equ_inputs"] = self.equ_inputs.index_select(0, equ_indices)

        ghost_inputs: Dict[int, torch.Tensor] = {}
        ghost_indices: Dict[int, torch.Tensor] = {}
        if self._ghost_points_per_neighbor > 0:
            ghost_idx = self._batch_indices(
                batch_idx, self._ghost_points_per_neighbor, self.batch_ghost, self._ghost_offsets
            )
            for rank in self._ghost_neighbor_ranks:
                points = self.recv_ghost_points[rank]
                ghost_inputs[rank] = points.index_select(0, ghost_idx)
                ghost_indices[rank] = ghost_idx.clone()
        sample["ghost_inputs"] = ghost_inputs
        sample["ghost_indices"] = ghost_indices
        return sample

    def _init_ghost_layout(self) -> None:
        if not self.recv_ghost_points:
            self._ghost_neighbor_ranks = []
            self._ghost_points_per_neighbor = 0
            return
        lengths = {rank: tensor.shape[0] for rank, tensor in self.recv_ghost_points.items()}
        uniq_lens = set(lengths.values())
        if len(uniq_lens) != 1:
            raise ValueError("All recv ghost layers must contain the same number of samples.")
        self._ghost_points_per_neighbor = next(iter(uniq_lens))
        self._ghost_neighbor_ranks = sorted(self.recv_ghost_points.keys())

    def _batch_indices(self, batch_idx: int, length: int, chunk_size: int, offsets: torch.Tensor) -> torch.Tensor:
        if length <= 0:
            raise ValueError("Cannot build batch indices for empty tensors.")
        start = batch_idx * chunk_size
        idx = start + offsets
        if self.wrap_around:
            return idx % length
        end = start + chunk_size
        if end > length:
            raise IndexError(
                f"Batch {batch_idx} would exceed available samples (end={end} > length={length}) "
                "with wrap_around disabled."
            )
        return idx

    def _infer_input_dim(self) -> int:
        if self.obs_inputs.dim() == 2:
            return self.obs_inputs.shape[1]
        if self.equ_inputs.dim() == 2:
            return self.equ_inputs.shape[1]
        for tensor in self.recv_ghost_points.values():
            if tensor.dim() == 2:
                return tensor.shape[1]
        return 0


__all__ = ["PINNDataset"]
