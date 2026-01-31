from __future__ import annotations

from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .base import Domain


class DomainLayout:
    """Deterministic domain decomposition shared by all processes."""

    def __init__(
        self,
        global_domain: Domain,
        spatial_split_shape: Sequence[int],
        time_split_shape: Optional[int] = None,
    ) -> None:
        if len(spatial_split_shape) != global_domain.spatial_dim:
            raise ValueError("spatial_split_shape must match spatial dimensions.")
        if any(n <= 0 for n in spatial_split_shape):
            raise ValueError("All entries in spatial_split_shape must be positive.")
        if global_domain.time_dim == 0 and time_split_shape not in (None, 1):
            raise ValueError("time_split_shape is not applicable when time_dim == 0.")
        if global_domain.time_dim == 1:
            if time_split_shape is None:
                time_split_shape = 1
            if time_split_shape <= 0:
                raise ValueError("time_split_shape must be positive.")
        else:
            time_split_shape = 1

        self.global_domain = global_domain
        self.spatial_split_shape = tuple(int(n) for n in spatial_split_shape)
        self.time_split = int(time_split_shape)
        self.rank_domain_dict: Dict[int, Domain] = {}
        self._rank_indices: Dict[int, Tuple[int, ...]] = {}

        spatial_edges = [
            np.linspace(bound[0], bound[1], splits + 1)
            for bound, splits in zip(global_domain.spatial_bounds_list, self.spatial_split_shape)
        ]
        time_bounds = global_domain.time_bounds_list
        if global_domain.time_dim == 1 and time_bounds is not None:
            time_edges = np.linspace(time_bounds[0], time_bounds[1], self.time_split + 1)
        else:
            time_edges = None

        axis_ranges: List[range] = [range(s) for s in self.spatial_split_shape]
        if global_domain.time_dim == 1:
            axis_ranges.append(range(self.time_split))

        for rank, indices in enumerate(product(*axis_ranges)):
            spatial_indices = indices[: global_domain.spatial_dim]
            time_index = indices[global_domain.spatial_dim] if global_domain.time_dim == 1 else None

            spatial_bounds = []
            for dim, idx in enumerate(spatial_indices):
                edges = spatial_edges[dim]
                spatial_bounds.append([float(edges[idx]), float(edges[idx + 1])])

            if global_domain.time_dim == 1 and time_edges is not None and time_index is not None:
                sub_time_bounds = [float(time_edges[time_index]), float(time_edges[time_index + 1])]
            else:
                sub_time_bounds = None

            self.rank_domain_dict[rank] = Domain(
                spatial_dim=global_domain.spatial_dim,
                time_dim=global_domain.time_dim,
                spatial_bounds=spatial_bounds,
                time_bounds=sub_time_bounds,
            )
            self._rank_indices[rank] = tuple(int(i) for i in indices)

        self.num_ranks = len(self.rank_domain_dict)
        expected_ranks = int(np.prod(self.spatial_split_shape) * self.time_split)
        if self.num_ranks != expected_ranks:
            raise RuntimeError("Mismatch between generated ranks and split shapes.")

    # ===============================================================
    # Core methods
    def build_ghost_layer_for_rank(
        self,
        rank: int,
        spatial_thickness: Union[float, Sequence[float]],
        time_thickness: Optional[float],
    ) -> Tuple[Dict[int, Domain], Dict[int, Domain]]:
        """Return send and receive ghost domains for each neighbor of rank."""
        if rank not in self.rank_domain_dict:
            raise ValueError(f"Unknown rank {rank}.")
        my_domain = self.rank_domain_dict[rank]
        indices = list(self._rank_indices[rank])
        axis_shape = self.axis_partition_shape()

        spatial_thicknesses = self._spatial_thickness_per_dim(spatial_thickness)
        if self.global_domain.time_dim == 1:
            if time_thickness is None or time_thickness <= 0.0:
                raise ValueError("time_thickness must be positive when time dimension exists.")
        else:
            time_thickness = None

        send_domains: Dict[int, Domain] = {}
        recv_domains: Dict[int, Domain] = {}

        total_axes = len(axis_shape)
        for axis in range(total_axes):
            for direction in (-1, 1):
                neighbor_indices = indices.copy()
                neighbor_indices[axis] += direction
                if not (0 <= neighbor_indices[axis] < axis_shape[axis]):
                    continue
                neighbor_rank = self._rank_from_indices(neighbor_indices)
                if neighbor_rank is None:
                    continue

                if axis < self.global_domain.spatial_dim:
                    thickness = spatial_thicknesses[axis]
                    recv_domain = my_domain.build_ghost_layer(
                        direction=direction,
                        spatial_dim=axis,
                        thickness=thickness,
                    )
                    neighbor_domain = self.rank_domain_dict[neighbor_rank]
                    send_domain = neighbor_domain.build_ghost_layer(
                        direction=-direction,
                        spatial_dim=axis,
                        thickness=thickness,
                    )
                else:
                    assert my_domain.time_dim == 1 and time_thickness is not None
                    recv_domain = my_domain.build_ghost_layer(
                        direction=direction,
                        spatial_dim=None,
                        time=True,
                        thickness=time_thickness,
                    )
                    neighbor_domain = self.rank_domain_dict[neighbor_rank]
                    send_domain = neighbor_domain.build_ghost_layer(
                        direction=-direction,
                        spatial_dim=None,
                        time=True,
                        thickness=time_thickness,
                    )

                recv_domains[neighbor_rank] = recv_domain
                send_domains[neighbor_rank] = send_domain

        return send_domains, recv_domains

    # ===============================================================
    # Helper methods

    def axis_partition_shape(self) -> Tuple[int, ...]:
        """Return the full (space + optional time) split shape."""
        if self.global_domain.time_dim == 1:
            return (*self.spatial_split_shape, self.time_split)
        return self.spatial_split_shape

    def get_rank_indices(self, rank: int) -> Tuple[int, ...]:
        """Return the n-D grid indices (spatial + optional time) for a rank."""
        if rank not in self._rank_indices:
            raise ValueError(f"Unknown rank {rank}.")
        return self._rank_indices[rank]

    def _rank_from_indices(self, indices: Sequence[int]) -> Optional[int]:
        axis_shape = self.axis_partition_shape()
        rank = 0
        multiplier = 1
        for axis in reversed(range(len(axis_shape))):
            rank += indices[axis] * multiplier
            multiplier *= axis_shape[axis]
        if 0 <= rank < self.num_ranks:
            return rank
        return None

    def _spatial_thickness_per_dim(self, spatial_thickness: Union[float, Sequence[float]]) -> Tuple[float, ...]:
        if isinstance(spatial_thickness, Iterable) and not isinstance(spatial_thickness, (int, float)):
            thickness = tuple(float(v) for v in spatial_thickness)
            if len(thickness) != self.global_domain.spatial_dim:
                raise ValueError("Spatial thickness iterable must match spatial dimensions.")
        else:
            thickness = tuple(float(spatial_thickness) for _ in range(self.global_domain.spatial_dim))
        if any(t <= 0.0 for t in thickness):
            raise ValueError("Spatial ghost layer thickness must be positive.")
        return thickness

    def __str__(self) -> str:
        lines = [
            "DomainLayout(",
            f"  global_domain={self.global_domain}",
            f"  spatial_split_shape={self.spatial_split_shape}, time_split={self.time_split}, num_ranks={self.num_ranks}",
            "  per_rank_domains:",
        ]
        for rank in range(self.num_ranks):
            indices = self.get_rank_indices(rank)
            domain = self.rank_domain_dict[rank]
            lines.append(f"    rank {rank} indices {indices}: {domain}")
        lines.append(")")
        return "\n".join(lines)


__all__ = ["DomainLayout"]
