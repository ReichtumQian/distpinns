from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import scipy.io
import torch

from distpinns.domain import Domain


DATA_FILENAME = "cavity_Re100.mat"


def build_domain() -> Domain:
    return Domain(spatial_dim=2, time_dim=0, spatial_bounds=[[0.0, 1.0], [0.0, 1.0]])


def load_dataset(data_dir: Path) -> Dict[str, torch.Tensor]:
    mat_path = data_dir / DATA_FILENAME
    if not mat_path.exists():
        raise FileNotFoundError(f"Missing dataset: {mat_path}")
    data = scipy.io.loadmat(mat_path)
    grid_shape = tuple(int(dim) for dim in data["X_ref"].shape)
    x = torch.tensor(data["X_ref"].reshape(-1, 1), dtype=torch.float32)
    y = torch.tensor(data["Y_ref"].reshape(-1, 1), dtype=torch.float32)
    u = torch.tensor(data["U_ref"].reshape(-1, 1), dtype=torch.float32)
    v = torch.tensor(data["V_ref"].reshape(-1, 1), dtype=torch.float32)
    inputs = torch.cat([x, y], dim=1)
    targets = torch.cat([u, v], dim=1)
    return {"inputs": inputs, "targets": targets, "grid_shape": grid_shape}


def subsample_uniform_grid(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    grid_shape: Tuple[int, int],
    *,
    nx: int,
    ny: int,
) -> Dict[str, torch.Tensor]:
    """Uniformly subsample a structured grid dataset.

    Parameters
    ----------
    inputs / targets:
        Flattened tensors with shape (N, 2) holding x/y and u/v columns.
    grid_shape:
        Original (ny_full, nx_full) grid shape matching the flattening order used in ``load_dataset``.
    nx / ny:
        Number of points selected along x/y axes.
    """
    if nx <= 0 or ny <= 0:
        raise ValueError("nx and ny must be positive.")
    if inputs.dim() != 2 or inputs.shape[1] != 2:
        raise ValueError("inputs must have shape (N, 2) for [x, y].")
    if targets.dim() != 2 or targets.shape[1] < 2:
        raise ValueError("targets must have shape (N, >=2) for [u, v, ...].")
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("inputs and targets must have the same number of rows.")

    ny_full, nx_full = (int(grid_shape[0]), int(grid_shape[1]))
    if ny_full <= 0 or nx_full <= 0:
        raise ValueError("grid_shape must contain positive dimensions.")
    if inputs.shape[0] != ny_full * nx_full:
        raise ValueError("grid_shape does not match the flattened input tensor length.")
    nx = min(int(nx), nx_full)
    ny = min(int(ny), ny_full)

    idx_x = torch.linspace(0, nx_full - 1, steps=nx, dtype=torch.long)
    idx_y = torch.linspace(0, ny_full - 1, steps=ny, dtype=torch.long)
    grid_y, grid_x = torch.meshgrid(idx_y, idx_x, indexing="ij")
    flat_idx = (grid_y * nx_full + grid_x).reshape(-1)

    return {
        "inputs": inputs.index_select(0, flat_idx).clone(),
        "targets": targets.index_select(0, flat_idx).clone(),
        "grid_shape": (ny, nx),
    }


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
