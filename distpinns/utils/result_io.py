from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import scipy.io
import torch

ArrayValue = torch.Tensor | np.ndarray | Sequence[float] | float | int


def _to_numpy(value: ArrayValue) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def save_prediction_to_mat(
    path: Path,
    predictions: torch.Tensor,
    output_shape: Sequence[int],
    *,
    div_pred: Optional[torch.Tensor] = None,
    vorticity_pred: Optional[torch.Tensor] = None,
    loss_history: Optional[Mapping[str, Sequence[float]]] = None,
    lambda_params: Optional[Mapping[str, float]] = None,
    extra_fields: Optional[Mapping[str, ArrayValue]] = None,
) -> None:
    """Persist PINN predictions and diagnostics to a MATLAB .mat file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    data = predictions.detach().cpu().numpy()
    reshaped = data.reshape(*output_shape, data.shape[-1])
    spatial_dim = reshaped.shape[-1] - 1
    if spatial_dim <= 0:
        raise ValueError("Predictions must contain at least one velocity component and pressure.")

    mat_dict: dict[str, Any] = {}
    velocity_labels = ["U_pred", "V_pred", "W_pred"]
    for idx in range(spatial_dim):
        label = velocity_labels[idx] if idx < len(velocity_labels) else f"Vel{idx}_pred"
        mat_dict[label] = reshaped[..., idx]
    mat_dict["P_pred"] = reshaped[..., spatial_dim]
    if div_pred is not None:
        mat_dict["div_pred"] = div_pred.detach().cpu().numpy().reshape(*output_shape)
    if vorticity_pred is not None:
        vort = vorticity_pred.detach().cpu().numpy()
        if vort.shape[-1] == 1:
            mat_dict["O_pred"] = vort.reshape(*output_shape)
        else:
            mat_dict["O_pred"] = vort.reshape(*output_shape, vort.shape[-1])
    if loss_history:
        for key, values in loss_history.items():
            mat_dict[key] = np.asarray(values, dtype=np.float32)
        if "loss_obs" in loss_history and "loss_bcs" not in mat_dict:
            mat_dict["loss_bcs"] = np.asarray(loss_history["loss_obs"], dtype=np.float32)
    if lambda_params:
        for key, value in lambda_params.items():
            mat_dict[key] = float(value)
        if "lam_obs" in lambda_params and "lam_bcs" not in mat_dict:
            mat_dict["lam_bcs"] = float(lambda_params["lam_obs"])
    if extra_fields:
        for key, value in extra_fields.items():
            mat_dict[key] = _to_numpy(value)
    scipy.io.savemat(str(path), mat_dict)
