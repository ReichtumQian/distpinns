from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import torch

Number = Union[int, float]


@dataclass
class Domain:
    """Axis-aligned hyper-rectangle that optionally includes a time dimension."""

    spatial_dim: int
    time_dim: int
    spatial_bounds: Sequence[Sequence[Number]]
    time_bounds: Optional[Sequence[Number]] = None

    # ===============================================================
    # Main methods
    def build_ghost_layer(
        self,
        direction: int,
        spatial_dim: Optional[int],
        *,
        time: bool = False,
        thickness: float = 0.1,
    ) -> "Domain":
        """Create a domain that lies outside the current bounds."""
        if direction not in (-1, 1):
            raise ValueError("direction must be either -1 or 1.")
        if thickness <= 0.0:
            raise ValueError("thickness must be positive.")
        if time:
            if self.time_dim != 1 or self._time_bounds is None:
                raise ValueError("Time ghost layer requested but time dimension is not enabled.")
            if spatial_dim is not None:
                raise ValueError("spatial_dim must be None when building a time ghost layer.")
            new_time_bounds = self._time_bounds.copy()
            if direction == 1:
                new_time_bounds = [self._time_bounds[1], self._time_bounds[1] + thickness]
            else:
                new_time_bounds = [self._time_bounds[0] - thickness, self._time_bounds[0]]
            return Domain(
                spatial_dim=self.spatial_dim,
                time_dim=self.time_dim,
                spatial_bounds=self.spatial_bounds_list,
                time_bounds=new_time_bounds,
            )

        if spatial_dim is None or not (0 <= spatial_dim < self.spatial_dim):
            raise ValueError("spatial_dim must be provided for spatial ghost layers.")

        new_spatial_bounds = self.spatial_bounds_list
        lower, upper = new_spatial_bounds[spatial_dim]
        if direction == 1:
            new_spatial_bounds[spatial_dim] = [upper, upper + thickness]
        else:
            new_spatial_bounds[spatial_dim] = [lower - thickness, lower]

        return Domain(
            spatial_dim=self.spatial_dim,
            time_dim=self.time_dim,
            spatial_bounds=new_spatial_bounds,
            time_bounds=self.time_bounds_list,
        )

    def sample_points(
        self,
        num_points: int,
        seed: int = 0,
        sample_pool: Optional[torch.Tensor] = None,
        inclusive_upper: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        """Sample ``num_points`` either uniformly or from a provided candidate pool.

        ``inclusive_upper`` mirrors the DomainLayout convention for open/closed faces.
        When sub-domains tile a larger region, the upper boundary of interior tiles must
        be exclusive to avoid double-counting, while the final tile on an axis includes
        its upper bound. Passing this mask ensures pool-based sampling follows the same rule.
        """
        if num_points <= 0:
            raise ValueError("num_points must be positive.")

        if sample_pool is not None:
            if sample_pool.dim() != 2 or sample_pool.shape[1] != self.total_dim:
                raise ValueError("sample_pool must have shape (N, domain.total_dim).")
            mask = self.filter_points(sample_pool, inclusive_upper=inclusive_upper)
            candidates = sample_pool[mask]
            if candidates.shape[0] < num_points:
                raise ValueError(
                    f"Not enough candidate points inside the domain "
                    f"({candidates.shape[0]} available, {num_points} requested)."
                )
            generator = torch.Generator()
            generator.manual_seed(seed)
            perm = torch.randperm(candidates.shape[0], generator=generator)
            selected = perm[:num_points]
            return candidates.index_select(0, selected).clone()

        generator = torch.Generator()
        generator.manual_seed(seed)

        coords: List[torch.Tensor] = []
        if self.time_dim == 1 and self._time_bounds is not None:
            lower, upper = self._time_bounds
            t = torch.rand((num_points, 1), generator=generator)
            coords.append(lower + (upper - lower) * t)

        for bound in self._spatial_bounds:
            lower, upper = bound
            rand = torch.rand((num_points, 1), generator=generator)
            coords.append(lower + (upper - lower) * rand)

        return torch.cat(coords, dim=1)

    def filter_points(
        self,
        points: torch.Tensor,
        *,
        inclusive_upper: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        """Return a boolean mask indicating which points lie within the domain bounds.

        ``inclusive_upper`` uses the same convention as ``sample_points``: for axes where
        the sub-domain is not at the global maximum, the upper face should be exclusive
        to avoid duplicate samples when tiling the domain.
        """
        if points.dim() != 2 or points.shape[1] != self.total_dim:
            raise ValueError("points must have shape (N, domain.total_dim).")

        if inclusive_upper is None:
            inclusive_upper = [True] * self.total_dim
        elif len(inclusive_upper) != self.total_dim:
            raise ValueError("inclusive_upper must have length equal to the domain dimension.")

        mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
        coord_offset = 0
        idx = 0

        if self.time_dim == 1 and self._time_bounds is not None:
            lower, upper = self._time_bounds
            mask &= self._within_axis(points[:, 0], lower, upper, inclusive_upper[idx])
            coord_offset = 1
            idx += 1

        for dim in range(self.spatial_dim):
            lower, upper = self._spatial_bounds[dim]
            axis_mask = inclusive_upper[idx] if idx < len(inclusive_upper) else True
            mask &= self._within_axis(points[:, coord_offset + dim], lower, upper, axis_mask)
            idx += 1

        return mask

    # ===============================================================
    # Property methods
    @property
    def total_dim(self) -> int:
        return self.spatial_dim + self.time_dim

    @property
    def spatial_bounds_list(self) -> List[List[float]]:
        return [b.copy() for b in self._spatial_bounds]

    @property
    def time_bounds_list(self) -> Optional[List[float]]:
        if self._time_bounds is None:
            return None
        return self._time_bounds.copy()

    # ===============================================================
    # Helper methods
    @staticmethod
    def _validate_bound(bound: Sequence[Number]) -> List[float]:
        if len(bound) != 2:
            raise ValueError("Each bound must have [min, max].")
        lower, upper = float(bound[0]), float(bound[1])
        if lower >= upper:
            raise ValueError("Lower bound must be smaller than upper bound.")
        return [lower, upper]

    @staticmethod
    def _within_axis(values: torch.Tensor, lower: float, upper: float, inclusive_upper: bool) -> torch.Tensor:
        lower_mask = values >= lower
        if inclusive_upper:
            upper_mask = values <= upper
        else:
            upper_mask = values < upper
        return lower_mask & upper_mask

    def __post_init__(self) -> None:
        if self.spatial_dim <= 0:
            raise ValueError("spatial_dim must be positive.")
        if self.time_dim not in (0, 1):
            raise ValueError("time_dim must be 0 (steady) or 1 (unsteady).")
        if len(self.spatial_bounds) != self.spatial_dim:
            raise ValueError("spatial_bounds must provide bounds for each spatial dimension.")
        self._spatial_bounds = [self._validate_bound(b) for b in self.spatial_bounds]

        if self.time_dim == 1:
            if self.time_bounds is None:
                raise ValueError("time_bounds is required when time_dim == 1.")
            self._time_bounds = self._validate_bound(self.time_bounds)
        else:
            self._time_bounds = None

    def __str__(self) -> str:
        axis_parts = [
            f"axis{dim}={self._format_interval(bounds[0], bounds[1])}"
            for dim, bounds in enumerate(self._spatial_bounds)
        ]
        if self.time_dim == 1 and self._time_bounds is not None:
            axis_parts.append(f"time={self._format_interval(self._time_bounds[0], self._time_bounds[1])}")
        axes = ", ".join(axis_parts)
        return f"Domain(spatial_dim={self.spatial_dim}, time_dim={self.time_dim}, {axes})"

    @staticmethod
    def _format_interval(lower: float, upper: float) -> str:
        size = upper - lower
        return f"[{lower:.4f}, {upper:.4f}] (size={size:.4f})"


__all__ = ["Domain"]
