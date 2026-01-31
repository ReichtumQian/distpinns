from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import scipy.io
import torch

from distpinns.domain import Domain


DATA_FILENAME = "cylinder2D_Re100_ref.mat"
CYLINDER_RADIUS = 0.5
CYLINDER_CENTER = (0.0, 0.0)


def load_dataset(data_dir: Path, max_snapshots: int | None) -> Dict[str, torch.Tensor]:
    mat_path = data_dir / DATA_FILENAME
    if not mat_path.exists():
        raise FileNotFoundError(f"Missing dataset: {mat_path}")
    data = scipy.io.loadmat(mat_path)
    slice_cols = slice(0, max_snapshots) if max_snapshots is not None else slice(None)
    tensors = {}
    for key in ("T_star", "X_star", "Y_star", "U_star", "V_star"):
        arr = data[key][:, slice_cols]
        tensors[key] = torch.tensor(arr.reshape(-1, 1), dtype=torch.float32)
    inputs = torch.cat([tensors["T_star"], tensors["X_star"], tensors["Y_star"]], dim=1)
    targets = torch.cat([tensors["U_star"], tensors["V_star"]], dim=1)
    spatial_bounds = [
        [float(data["x_min"][0, 0]), float(data["x_max"][0, 0])],
        [float(data["y_min"][0, 0]), float(data["y_max"][0, 0])],
    ]
    time_bounds = [float(inputs[:, 0].min().item()), float(inputs[:, 0].max().item())]
    field_shape = tuple(int(dim) for dim in data["X_star"][:, slice_cols].shape)
    return {
        "inputs": inputs,
        "targets": targets,
        "spatial_bounds": spatial_bounds,
        "time_bounds": time_bounds,
        "field_shape": field_shape,
        "collocation_points": inputs,
    }


def build_domain(spatial_bounds, time_bounds) -> Domain:
    return Domain(spatial_dim=2, time_dim=1, spatial_bounds=spatial_bounds, time_bounds=time_bounds)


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
    """Sample collocation points while excluding the solid cylinder interior."""
    if num_points <= 0:
        return torch.empty((0, domain.total_dim), dtype=torch.float32)
    if domain.spatial_dim < 2:
        raise ValueError("Cylinder sampling requires at least two spatial dimensions.")

    free_fraction = _estimate_free_fraction(domain, radius)
    required_candidates = max(num_points, math.ceil(num_points / free_fraction * safety_factor))

    collected: List[torch.Tensor] = []
    attempts = 0
    seed = base_seed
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
        required_candidates = max(
            remaining,
            math.ceil(remaining / free_fraction * safety_factor),
        )

    stacked = torch.cat(collected, dim=0)
    return stacked[:num_points]


def _outside_cylinder_mask(
    points: torch.Tensor,
    domain: Domain,
    center: Tuple[float, float],
    radius: float,
) -> torch.Tensor:
    if domain.time_dim == 1:
        spatial = points[:, 1:]
    else:
        spatial = points
    if spatial.shape[1] < 2:
        raise ValueError("Need at least two spatial dimensions to mask cylinder points.")
    dx = spatial[:, 0] - center[0]
    dy = spatial[:, 1] - center[1]
    return dx.square() + dy.square() >= radius * radius


def _estimate_free_fraction(domain: Domain, radius: float) -> float:
    spatial_bounds = domain.spatial_bounds_list
    if len(spatial_bounds) < 2:
        raise ValueError("Cylinder sampling requires two spatial bounds.")
    width = spatial_bounds[0][1] - spatial_bounds[0][0]
    height = spatial_bounds[1][1] - spatial_bounds[1][0]
    domain_area = max(1e-8, width * height)
    blocked = min(domain_area, math.pi * radius * radius)
    free_fraction = max(1e-6, 1.0 - blocked / domain_area)
    return free_fraction
