from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from ..domain import Domain, DomainLayout


@dataclass
class ObservationData:
    inputs: torch.Tensor
    targets: torch.Tensor


@dataclass
class PINNData:
    obs_train_data: ObservationData
    obs_eval_data: ObservationData
    equ_data: torch.Tensor
    recv_ghost_layer_data_dict: Dict[int, torch.Tensor]
    send_ghost_layer_data_dict: Dict[int, torch.Tensor]


@dataclass
class PINNDataBuilderConfig:
    num_obs_train_points: int = 0
    num_obs_eval_points: int = 0
    num_equ_points: int = 0
    num_points_per_ghost_layer: int = 0
    spatial_ghost_layer_thickness: Union[float, tuple[float, ...]] = 0.1
    time_ghost_layer_thickness: Optional[float] = None
    base_seed: int = 0
    uniform_time_sampling: bool = True

    @classmethod
    def _resolved_default(cls, name: str, overrides: Optional[Mapping[str, Any]]) -> Any:
        if overrides and name in overrides:
            return overrides[name]
        return getattr(cls, name)

    @classmethod
    def add_to_parser(
        cls, parser: argparse.ArgumentParser, *, defaults: Optional[Mapping[str, Any]] = None
    ) -> argparse.ArgumentParser:
        group = parser.add_argument_group("PINN data builder")
        group.add_argument(
            "--num-obs-train",
            type=int,
            dest="num_obs_train_points",
            default=cls._resolved_default("num_obs_train_points", defaults),
            help="Number of observation samples per-rank for training.",
        )
        group.add_argument(
            "--num-obs-eval",
            type=int,
            dest="num_obs_eval_points",
            default=cls._resolved_default("num_obs_eval_points", defaults),
            help="Number of observation samples per-rank for evaluation.",
        )
        group.add_argument(
            "--num-equ",
            type=int,
            dest="num_equ_points",
            default=cls._resolved_default("num_equ_points", defaults),
            help="Number of PDE collocation samples per-rank.",
        )
        group.add_argument(
            "--num-ghost",
            type=int,
            dest="num_points_per_ghost_layer",
            default=cls._resolved_default("num_points_per_ghost_layer", defaults),
            help="Number of samples drawn for each ghost layer interface.",
        )
        group.add_argument(
            "--spatial-ghost-thickness",
            "--ghost-thickness",
            type=float,
            nargs="+",
            dest="spatial_ghost_layer_thickness",
            default=cls._resolved_default("spatial_ghost_layer_thickness", defaults),
            help=(
                "Spatial ghost layer thickness in the same (normalized) coordinate system as the inputs. "
                "Provide one value to use the same thickness for every spatial axis, or spatial_dim values "
                "for per-axis thickness."
            ),
        )
        group.add_argument(
            "--time-ghost-thickness",
            type=float,
            dest="time_ghost_layer_thickness",
            default=cls._resolved_default("time_ghost_layer_thickness", defaults),
            help="Thickness of time ghost layers for time-split domains.",
        )
        group.add_argument(
            "--seed",
            type=int,
            dest="base_seed",
            default=cls._resolved_default("base_seed", defaults),
            help="Base RNG seed used when sampling data for each rank.",
        )
        group.add_argument(
            "--disable-uniform-time-sampling",
            action="store_false",
            dest="uniform_time_sampling",
            default=cls._resolved_default("uniform_time_sampling", defaults),
            help="Disable even sampling of observation points across time snapshots when time_dim=1.",
        )
        return parser

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PINNDataBuilderConfig":
        field_names = {f.name for f in fields(cls)}
        values = {name: getattr(args, name) for name in field_names if hasattr(args, name)}
        thickness = values.get("spatial_ghost_layer_thickness")
        if isinstance(thickness, list):
            if len(thickness) == 1:
                values["spatial_ghost_layer_thickness"] = float(thickness[0])
            else:
                values["spatial_ghost_layer_thickness"] = tuple(float(v) for v in thickness)
        return cls(**values)

    def build(
        self,
        *,
        domain_layout: DomainLayout,
        obs_data: Mapping[str, torch.Tensor],
        device: Optional[torch.device] = None,
        collocation_points: Optional[torch.Tensor] = None,
    ) -> "PINNDataBuilder":
        return PINNDataBuilder(
            domain_layout=domain_layout,
            obs_data=obs_data,
            num_obs_train_points=self.num_obs_train_points,
            num_obs_eval_points=self.num_obs_eval_points,
            num_equ_points=self.num_equ_points,
            num_points_per_ghost_layer=self.num_points_per_ghost_layer,
            spatial_ghost_layer_thickness=self.spatial_ghost_layer_thickness,
            time_ghost_layer_thickness=self.time_ghost_layer_thickness,
            base_seed=self.base_seed,
            uniform_time_sampling=self.uniform_time_sampling,
            device=device,
            collocation_points=collocation_points,
        )


class PINNDataBuilder:
    """Create per-rank datasets from global observations and the domain layout."""

    OBS_SEED_OFFSET = 17
    EQU_SEED_OFFSET = 137

    def __init__(
        self,
        domain_layout: DomainLayout,
        obs_data: Mapping[str, torch.Tensor],
        num_obs_train_points: int,
        num_obs_eval_points: int,
        num_equ_points: int,
        num_points_per_ghost_layer: int,
        *,
        spatial_ghost_layer_thickness: Union[float, Sequence[float]] = 0.1,
        time_ghost_layer_thickness: Optional[float] = None,
        base_seed: int = 0,
        uniform_time_sampling: bool = True,
        device: Optional[torch.device] = None,
        collocation_points: Optional[torch.Tensor] = None,
    ) -> None:
        self.layout = domain_layout
        self.num_obs_train_points = self._validate_non_negative(num_obs_train_points, "num_obs_train_points")
        self.num_obs_eval_points = self._validate_non_negative(num_obs_eval_points, "num_obs_eval_points")
        self.num_equ_points = self._validate_non_negative(num_equ_points, "num_equ_points")
        self.num_points_per_ghost_layer = self._validate_non_negative(
            num_points_per_ghost_layer, "num_points_per_ghost_layer"
        )
        self.base_seed = int(base_seed)
        self.uniform_time_sampling = bool(uniform_time_sampling)

        self.device = self._resolve_device(obs_data, device)
        self.obs_inputs, self.obs_targets = self._prepare_obs_tensors(obs_data)

        self.input_dim = self.obs_inputs.shape[1]
        self.target_dim = self.obs_targets.shape[1]
        total_dim = self.layout.global_domain.total_dim
        if self.input_dim != total_dim:
            raise ValueError(f"Observation input dim ({self.input_dim}) must match domain dim ({total_dim}).")

        self.spatial_ghost_layer_thickness = spatial_ghost_layer_thickness
        if self.layout.global_domain.time_dim == 1:
            if time_ghost_layer_thickness is None:
                time_ghost_layer_thickness = 0.1
            if time_ghost_layer_thickness <= 0.0:
                raise ValueError("time_ghost_layer_thickness must be positive.")
        else:
            time_ghost_layer_thickness = None
        self.time_ghost_layer_thickness = time_ghost_layer_thickness

        self.equ_data_pool: Optional[torch.Tensor] = None
        if collocation_points is not None:
            if collocation_points.dim() != 2 or collocation_points.shape[1] != self.input_dim:
                raise ValueError(
                    "collocation_points must be a 2D tensor with the same number of columns as the domain dimension."
                )
            self.equ_data_pool = collocation_points.to(torch.device("cpu"))

    def build_data_for_rank(self, rank: int) -> PINNData:
        """Create the datasets for a specific rank."""
        obs_train, obs_eval = self._build_obs_data(rank)
        equ_data = self._build_equ_data(rank)
        send_data, recv_data = self._build_ghost_layer_data(rank)
        return PINNData(
            obs_train_data=obs_train,
            obs_eval_data=obs_eval,
            equ_data=equ_data,
            recv_ghost_layer_data_dict=recv_data,
            send_ghost_layer_data_dict=send_data,
        )

    def _build_obs_data(self, rank: int) -> Tuple[ObservationData, ObservationData]:
        mask = self._points_in_domain(self.obs_inputs, rank)
        inputs = self.obs_inputs[mask]
        targets = self.obs_targets[mask]
        num_available = inputs.shape[0]

        required = self.num_obs_train_points + self.num_obs_eval_points
        if num_available < required:
            raise ValueError(
                f"Rank {rank} requires {required} observation points but only {num_available} are available."
            )

        if required == 0:
            return self._empty_observation(), self._empty_observation()

        snapshot_bounds = []
        if self.uniform_time_sampling and self.layout.global_domain.time_dim == 1 and num_available > 0:
            time_values = inputs[:, 0]
            order = torch.argsort(time_values)
            if not torch.equal(order, torch.arange(num_available, device=order.device)):
                inputs = inputs.index_select(0, order)
                targets = targets.index_select(0, order)
            snapshot_bounds = self._compute_snapshot_bounds(inputs)
            if not snapshot_bounds:
                raise RuntimeError(
                    "Uniform time sampling requested but unable to infer snapshot boundaries. "
                    "Ensure observation inputs are sorted by time or disable uniform sampling."
                )

        if snapshot_bounds:
            train_idx = self._sample_uniform_time_indices(
                rank,
                snapshot_bounds,
                num_available,
                self.num_obs_train_points,
                seed_offset=self.OBS_SEED_OFFSET,
            )
            remaining_mask = torch.ones(num_available, dtype=torch.bool, device=train_idx.device)
            if train_idx.numel() > 0:
                remaining_mask[train_idx] = False
            eval_idx = self._sample_uniform_time_indices(
                rank,
                snapshot_bounds,
                num_available,
                self.num_obs_eval_points,
                seed_offset=self.OBS_SEED_OFFSET + 1,
                availability_mask=remaining_mask,
            )
        else:
            perm = self._rank_permutation(num_available, rank, self.OBS_SEED_OFFSET)
            train_idx = perm[: self.num_obs_train_points]
            eval_idx = perm[self.num_obs_train_points : self.num_obs_train_points + self.num_obs_eval_points]

        obs_train = ObservationData(
            inputs=inputs.index_select(0, train_idx).clone(),
            targets=targets.index_select(0, train_idx).clone(),
        )
        if self.num_obs_eval_points > 0:
            obs_eval = ObservationData(
                inputs=inputs.index_select(0, eval_idx).clone(),
                targets=targets.index_select(0, eval_idx).clone(),
            )
        else:
            obs_eval = self._empty_observation()

        return obs_train, obs_eval

    def _build_equ_data(self, rank: int) -> torch.Tensor:
        domain = self.layout.rank_domain_dict[rank]
        if self.equ_data_pool is None:
            return self._sample_domain_points(
                domain,
                self.num_equ_points,
                seed=self._rank_seed(rank, self.EQU_SEED_OFFSET),
            )

        inclusive_mask = self._inclusive_upper_mask(rank)
        mask = domain.filter_points(self.equ_data_pool, inclusive_upper=inclusive_mask)
        candidates = self.equ_data_pool[mask]
        if candidates.shape[0] < self.num_equ_points:
            raise ValueError(
                f"Rank {rank} has only {candidates.shape[0]} collocation candidates inside its domain "
                f"but {self.num_equ_points} were requested."
            )

        perm = self._rank_permutation(candidates.shape[0], rank, self.EQU_SEED_OFFSET)
        selected = perm[: self.num_equ_points]
        points = candidates.index_select(0, selected).clone()
        return points.to(self.device)

    def _build_ghost_layer_data(self, rank: int) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if self.num_points_per_ghost_layer == 0:
            return {}, {}
        send_domains, recv_domains = self.layout.build_ghost_layer_for_rank(
            rank,
            spatial_thickness=self.spatial_ghost_layer_thickness,
            time_thickness=self.time_ghost_layer_thickness,
        )
        send_data: Dict[int, torch.Tensor] = {}
        recv_data: Dict[int, torch.Tensor] = {}

        for neighbor_rank, domain in send_domains.items():
            seed = self.generate_shared_seed(rank, neighbor_rank, base_seed=self.base_seed)
            send_data[neighbor_rank] = self._sample_domain_points(
                domain,
                self.num_points_per_ghost_layer,
                seed=seed,
                sample_pool=self.equ_data_pool,
            )

        for neighbor_rank, domain in recv_domains.items():
            seed = self.generate_shared_seed(rank, neighbor_rank, base_seed=self.base_seed)
            recv_data[neighbor_rank] = self._sample_domain_points(
                domain,
                self.num_points_per_ghost_layer,
                seed=seed,
                sample_pool=self.equ_data_pool,
            )

        return send_data, recv_data

    def _points_in_domain(self, points: torch.Tensor, rank: int) -> torch.Tensor:
        domain = self.layout.rank_domain_dict[rank]
        inclusive_mask = self._inclusive_upper_mask(rank)
        return domain.filter_points(points, inclusive_upper=inclusive_mask)

    def _sample_domain_points(
        self,
        domain: Domain,
        num_points: int,
        seed: int,
        *,
        sample_pool: Optional[torch.Tensor] = None,
        inclusive_mask: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        if num_points <= 0:
            return torch.empty((0, domain.total_dim), device=self.device)
        points = domain.sample_points(
            num_points,
            seed=seed,
            sample_pool=sample_pool,
            inclusive_upper=inclusive_mask,
        )
        return points.to(self.device)

    def _rank_permutation(self, length: int, rank: int, offset: int) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._rank_seed(rank, offset))
        perm = torch.randperm(length, generator=generator)
        if self.device.type != "cpu":
            perm = perm.to(self.device)
        return perm

    def _rank_seed(self, rank: int, offset: int) -> int:
        return self.base_seed + rank * 7919 + offset * 104729

    def _inclusive_upper_mask(self, rank: int) -> List[bool]:
        domain = self.layout.rank_domain_dict[rank]
        axis_shape = self.layout.axis_partition_shape()
        indices = self.layout.get_rank_indices(rank)
        mask: List[bool] = []
        if domain.time_dim == 1:
            time_axis = len(axis_shape) - 1
            mask.append(indices[time_axis] == axis_shape[time_axis] - 1)
        for dim in range(domain.spatial_dim):
            mask.append(indices[dim] == axis_shape[dim] - 1)
        return mask

    def _empty_observation(self) -> ObservationData:
        return ObservationData(
            inputs=torch.empty((0, self.input_dim), device=self.device),
            targets=torch.empty((0, self.target_dim), device=self.device),
        )

    def _prepare_obs_tensors(self, obs_data: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if "inputs" not in obs_data or "targets" not in obs_data:
            raise KeyError("obs_data must contain 'inputs' and 'targets' tensors.")
        inputs = obs_data["inputs"]
        targets = obs_data["targets"]
        if inputs.dim() != 2:
            raise ValueError("obs_data['inputs'] must be a 2D tensor.")
        if targets.dim() != 2:
            raise ValueError("obs_data['targets'] must be a 2D tensor.")
        if inputs.shape[0] != targets.shape[0]:
            raise ValueError("obs_data inputs and targets must have the same number of samples.")

        inputs = inputs.to(self.device)
        targets = targets.to(self.device)
        return inputs, targets

    def _resolve_device(
        self,
        obs_data: Mapping[str, torch.Tensor],
        device: Optional[torch.device],
    ) -> torch.device:
        if device is not None:
            return torch.device(device)
        ref_tensor = obs_data.get("inputs")
        if ref_tensor is None:
            raise KeyError("obs_data must contain 'inputs' tensor to infer the device.")
        return ref_tensor.device

    @staticmethod
    def _validate_non_negative(value: int, name: str) -> int:
        if value < 0:
            raise ValueError(f"{name} must be non-negative.")
        return int(value)

    @staticmethod
    def generate_shared_seed(rank1: int, rank2: int, base_seed: int = 0) -> int:
        """Generate a deterministic shared seed for two ranks."""
        a, b = sorted((int(rank1), int(rank2)))
        return base_seed + (a + 1) * 2654435761 % 2**31 + (b + 1) * 40503

    def _compute_snapshot_bounds(self, inputs: torch.Tensor) -> List[Tuple[int, int]]:
        if inputs.shape[0] == 0 or self.layout.global_domain.time_dim != 1:
            return []
        time_column = inputs[:, 0].detach().cpu()
        bounds: List[Tuple[int, int]] = []
        start = 0
        current = time_column[0].item()
        tol = 1e-9
        for idx in range(1, time_column.shape[0]):
            val = time_column[idx].item()
            if abs(val - current) > tol:
                bounds.append((start, idx))
                start = idx
                current = val
        bounds.append((start, time_column.shape[0]))
        return bounds

    def _sample_uniform_time_indices(
        self,
        rank: int,
        snapshot_bounds: Sequence[Tuple[int, int]],
        total_points: int,
        num_samples: int,
        *,
        seed_offset: int,
        availability_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if num_samples <= 0 or total_points == 0 or not snapshot_bounds:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        counts = self._distribute_counts(len(snapshot_bounds), num_samples)
        base_seed = self._rank_seed(rank, seed_offset)
        if availability_mask is None:
            mask = torch.ones(total_points, dtype=torch.bool)
        else:
            mask = availability_mask.to(torch.device("cpu")).clone()
        selected: List[torch.Tensor] = []
        for snap_idx, (start, end) in enumerate(snapshot_bounds):
            quota = counts[snap_idx]
            if quota <= 0:
                continue
            available = torch.arange(start, end, dtype=torch.long)
            available = available[mask[start:end]]
            if available.numel() == 0:
                continue
            generator = torch.Generator(device="cpu")
            generator.manual_seed(base_seed + snap_idx * 7919)
            perm = torch.randperm(available.numel(), generator=generator)
            take = min(quota, available.numel())
            chosen = available.index_select(0, perm[:take])
            selected.append(chosen)
        if not selected:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        stacked = torch.cat(selected)
        if self.device.type != "cpu":
            stacked = stacked.to(self.device)
        return stacked

    @staticmethod
    def _distribute_counts(num_buckets: int, total: int) -> List[int]:
        if num_buckets <= 0:
            return []
        base = total // num_buckets
        remainder = total % num_buckets
        counts = []
        for idx in range(num_buckets):
            counts.append(base + (1 if idx < remainder else 0))
        return counts


__all__ = ["ObservationData", "PINNData", "PINNDataBuilder", "PINNDataBuilderConfig"]
