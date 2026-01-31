from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from distpinns.domain import Domain
from .convert_data import convert_csv_to_tensor

CYLINDER_RADIUS = 0.5
CYLINDER_CENTER = (0.0, 0.0)


def _default_cache_name(
    start_index: Optional[int],
    end_index: Optional[int],
    max_snapshots: Optional[int],
) -> str:
    parts = ["cylinder3d"]
    if start_index is not None or end_index is not None:
        parts.append(f"{start_index or 'min'}_{end_index or 'max'}")
    if max_snapshots is not None:
        parts.append(f"max{max_snapshots}")
    parts.append("dataset.pt")
    return "_".join(str(p) for p in parts)


def load_dataset(
    data_dir: Path,
    *,
    cache_path: Optional[Path] = None,
    start_index: Optional[int] = None,
    end_index: Optional[int] = None,
    max_snapshots: Optional[int] = None,
    t0_index: int = 601,
    dt: float = 0.15,
    regenerate_cache: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load the cylinder3D dataset as tensors, converting from CSV when necessary."""

    data_dir = Path(data_dir)
    if cache_path is None:
        cache_path = data_dir / _default_cache_name(start_index, end_index, max_snapshots)
    cache_path = Path(cache_path)

    if regenerate_cache or not cache_path.exists():
        convert_csv_to_tensor(
            data_dir=data_dir,
            output_path=cache_path,
            start_index=start_index,
            end_index=end_index,
            max_snapshots=max_snapshots,
            t0_index=t0_index,
            dt=dt,
        )

    payload = torch.load(cache_path, map_location="cpu")
    coords = payload["coords"]
    targets = payload["targets"]
    if coords.dim() != 2 or coords.shape[1] != 4:
        raise ValueError("coords tensor must have shape (N, 4) for [t, x, y, z].")
    if targets.shape[1] < 4:
        raise ValueError("targets tensor must contain at least [u, v, w, p].")

    time_bounds = [float(coords[:, 0].min().item()), float(coords[:, 0].max().item())]
    spatial_bounds = []
    for axis in range(1, 4):
        axis_values = coords[:, axis]
        spatial_bounds.append([float(axis_values.min().item()), float(axis_values.max().item())])

    dataset = {
        "inputs": coords,
        "targets": targets[:, :4],
        "spatial_bounds": spatial_bounds,
        "time_bounds": time_bounds,
        "collocation_points": coords,
        "metadata": {
            "file_indices": payload.get("file_indices"),
            "t0_index": payload.get("t0_index", t0_index),
            "dt": payload.get("dt", dt),
            "cache_path": str(cache_path),
        },
    }
    return dataset


def build_domain(spatial_bounds, time_bounds) -> Domain:
    return Domain(spatial_dim=3, time_dim=1, spatial_bounds=spatial_bounds, time_bounds=time_bounds)


def build_layer_dims(domain: Domain, hidden_dim: int, hidden_layers: int) -> List[int]:
    hidden = [hidden_dim] * hidden_layers
    return [domain.total_dim, *hidden, domain.spatial_dim + 1]


def compute_velocity_rel_l2(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    spatial_dim: int,
) -> tuple[float, List[float]]:
    velocities = predictions[:, :spatial_dim]
    target_vel = targets[:, :spatial_dim]
    overall = torch.linalg.norm(velocities - target_vel) / torch.linalg.norm(target_vel)
    comp_errors: List[float] = []
    eps = 1e-12
    for comp in range(spatial_dim):
        num = torch.linalg.norm(velocities[:, comp] - target_vel[:, comp])
        denom = torch.linalg.norm(target_vel[:, comp]) + eps
        comp_errors.append((num / denom).item())
    return overall.item(), comp_errors


def filter_collocation_points_outside_cylinder(
    points: torch.Tensor,
    *,
    center: Tuple[float, float] = CYLINDER_CENTER,
    radius: float = CYLINDER_RADIUS,
) -> torch.Tensor:
    """Filter collocation points to exclude the solid cylinder interior (x-y plane)."""
    if points.dim() != 2:
        raise ValueError("points must be a 2D tensor.")
    if points.shape[1] < 3:
        raise ValueError("points must have at least (t,x,y) or (x,y) columns.")
    if radius <= 0.0:
        raise ValueError("radius must be positive.")

    spatial = points[:, 1:] if points.shape[1] >= 4 else points
    dx = spatial[:, 0] - float(center[0])
    dy = spatial[:, 1] - float(center[1])
    mask = dx.square() + dy.square() >= float(radius) ** 2
    return points[mask]


def sample_cylinder_collocation_points(
    domain: Domain,
    num_points: int,
    *,
    center: Tuple[float, float] = CYLINDER_CENTER,
    radius: float = CYLINDER_RADIUS,
    base_seed: int = 0,
    safety_factor: float = 1.1,
    max_attempts: int = 5,
) -> torch.Tensor:
    """Sample points in ``domain`` while excluding the solid cylinder interior (x-y plane)."""
    if num_points <= 0:
        return torch.empty((0, domain.total_dim), dtype=torch.float32)
    if domain.spatial_dim < 2:
        raise ValueError("Cylinder sampling requires at least two spatial dimensions.")
    if radius <= 0.0:
        raise ValueError("radius must be positive.")

    free_fraction = _estimate_free_fraction(domain, radius)
    required_candidates = max(num_points, math.ceil(num_points / free_fraction * safety_factor))

    collected: List[torch.Tensor] = []
    attempts = 0
    seed = int(base_seed)
    remaining = num_points
    while remaining > 0:
        candidates = domain.sample_points(required_candidates, seed=seed)
        seed += 1
        mask = _outside_cylinder_mask(candidates, domain, center, radius)
        filtered = candidates[mask]
        if filtered.numel() > 0:
            collected.append(filtered)
            remaining = num_points - sum(chunk.shape[0] for chunk in collected)
        else:
            remaining = num_points
        attempts += 1
        if remaining <= 0:
            break
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Unable to gather {num_points} cylinder-safe samples after {attempts} attempts. "
                "Consider increasing safety_factor."
            )
        required_candidates = max(remaining, math.ceil(remaining / free_fraction * safety_factor))

    stacked = torch.cat(collected, dim=0)
    return stacked[:num_points]


def _outside_cylinder_mask(
    points: torch.Tensor,
    domain: Domain,
    center: Tuple[float, float],
    radius: float,
) -> torch.Tensor:
    spatial = points[:, 1:] if domain.time_dim == 1 else points
    dx = spatial[:, 0] - float(center[0])
    dy = spatial[:, 1] - float(center[1])
    return dx.square() + dy.square() >= float(radius) ** 2


def _estimate_free_fraction(domain: Domain, radius: float) -> float:
    spatial_bounds = domain.spatial_bounds_list
    if len(spatial_bounds) < 2:
        raise ValueError("Cylinder sampling requires two spatial bounds.")
    width = spatial_bounds[0][1] - spatial_bounds[0][0]
    height = spatial_bounds[1][1] - spatial_bounds[1][0]
    domain_area = max(1e-8, width * height)
    blocked = min(domain_area, math.pi * float(radius) ** 2)
    return max(1e-6, 1.0 - blocked / domain_area)


__all__ = [
    "CYLINDER_CENTER",
    "CYLINDER_RADIUS",
    "build_domain",
    "build_layer_dims",
    "compute_velocity_rel_l2",
    "filter_collocation_points_outside_cylinder",
    "load_dataset",
    "sample_cylinder_collocation_points",
]
