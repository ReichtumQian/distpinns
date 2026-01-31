from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import pytorch_lightning as pl

from ..domain import Domain, DomainLayout
from .feed_forward import FeedForwardNet


class Global_NSFNet(pl.LightningModule):
    """Wrapper around all sub-domain networks for inference / deployment."""

    def __init__(
        self,
        layout: DomainLayout,
        layer_dims: Sequence[int],
        *,
        activation: Optional[Union[str, nn.Module]] = None,
        anchor_point: Optional[Sequence[float]] = None,
        anchor_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.layer_dims = list(layer_dims)
        self.rank_domain_list: List[Tuple[int, Domain]] = sorted(layout.rank_domain_dict.items(), key=lambda x: x[0])
        self.axis_shape = layout.axis_partition_shape()
        self.networks = nn.ModuleList(
            [FeedForwardNet(self.layer_dims, activation=activation) for _ in self.rank_domain_list]
        )
        self.anchor_point = tuple(float(v) for v in anchor_point) if anchor_point is not None else None
        self.anchor_p = float(anchor_p)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        ranks = self._find_rank_for_point(inputs)
        outputs = torch.zeros(inputs.shape[0], self.layer_dims[-1], device=inputs.device, dtype=inputs.dtype)
        unique_ranks = torch.unique(ranks)
        for rank in unique_ranks.tolist():
            mask = ranks == rank
            if not mask.any():
                continue
            rank_inputs = inputs[mask]
            rank_outputs = self.networks[rank](rank_inputs)

            if self.anchor_point is not None:
                domain = self.rank_domain_list[rank][1]
                if len(self.anchor_point) != domain.spatial_dim:
                    raise ValueError(
                        f"anchor_point must have length {domain.spatial_dim} for spatial_dim={domain.spatial_dim}."
                    )
                in_domain = True
                spatial_bounds = domain.spatial_bounds_list
                for dim, value in enumerate(self.anchor_point):
                    lower, upper = spatial_bounds[dim]
                    if not (lower <= float(value) <= upper):
                        in_domain = False
                        break

                if in_domain:
                    ref_inputs = rank_inputs.clone()
                    coord_offset = 1 if domain.time_dim == 1 else 0
                    for dim, value in enumerate(self.anchor_point):
                        ref_inputs[:, coord_offset + dim] = float(value)
                    ref_outputs = self.networks[rank](ref_inputs)
                    pressure = rank_outputs[:, -1:] - ref_outputs[:, -1:] + self.anchor_p
                    rank_outputs = torch.cat([rank_outputs[:, :-1], pressure], dim=1)

            outputs[mask] = rank_outputs
        return outputs

    def load(self, checkpoint_paths: Sequence[Optional[str]]) -> None:
        for rank, ckpt_path in enumerate(checkpoint_paths):
            if not ckpt_path:
                continue
            state = torch.load(ckpt_path, map_location="cpu")
            state_dict = state["state_dict"] if "state_dict" in state else state
            module_state = self._extract_network_state(self.networks[rank], state_dict, rank)
            self.networks[rank].load_state_dict(module_state, strict=True)

    def predict_full_domain(
        self,
        inputs: torch.Tensor,
        *,
        batch_size: int = 65536,
        compute_divergence: bool = False,
        compute_vorticity: bool = False,
        compute_acceleration: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        inference_device = torch.device(device) if device is not None else torch.device("cpu")
        self.to(inference_device)
        self.eval()

        domain = self.layout.global_domain
        spatial_dim = domain.spatial_dim
        preds: List[torch.Tensor] = []
        divs: List[torch.Tensor] = []
        vorts: List[torch.Tensor] = []
        accs: List[torch.Tensor] = []
        num_points = inputs.shape[0]
        need_grads = compute_divergence or compute_vorticity or compute_acceleration
        if compute_acceleration and domain.time_dim != 1:
            raise ValueError("compute_acceleration requires domains with time_dim == 1.")
        if compute_vorticity and spatial_dim < 2:
            raise ValueError("compute_vorticity requires spatial_dim >= 2.")
        coord_offset = domain.time_dim
        for start in range(0, num_points, batch_size):
            end = min(start + batch_size, num_points)
            batch = inputs[start:end].to(inference_device)
            accel_tensor: Optional[torch.Tensor] = None
            if need_grads:
                batch = batch.clone().detach().requires_grad_(True)
                outputs = self(batch)
                velocities = outputs[:, :spatial_dim]
                grads_per_comp: List[torch.Tensor] = []
                for comp in range(spatial_dim):
                    grad_outputs = torch.ones_like(velocities[:, comp])
                    grad = torch.autograd.grad(
                        velocities[:, comp],
                        batch,
                        grad_outputs=grad_outputs,
                        retain_graph=comp < spatial_dim - 1,
                        create_graph=False,
                    )[0]
                    grads_per_comp.append(grad)

                div: Optional[torch.Tensor] = None
                vort: Optional[torch.Tensor] = None
                if compute_acceleration:
                    accel_components = []
                    for comp in range(spatial_dim):
                        accel_components.append(grads_per_comp[comp][:, 0])
                    accel_tensor = torch.stack(accel_components, dim=1)
                if compute_divergence:
                    div_val = torch.zeros(batch.shape[0], device=inference_device, dtype=batch.dtype)
                    for comp in range(spatial_dim):
                        div_val = div_val + grads_per_comp[comp][:, coord_offset + comp]
                    div = div_val
                if compute_vorticity:
                    vort = self._compute_vorticity(grads_per_comp, coord_offset, spatial_dim)
            else:
                with torch.no_grad():
                    outputs = self(batch)
                div = None
                vort = None

            preds.append(outputs.detach().cpu())
            if compute_divergence and div is not None:
                divs.append(div.detach().cpu())
            if compute_vorticity and vort is not None:
                vorts.append(vort.detach().cpu())
            if compute_acceleration and accel_tensor is not None:
                accs.append(accel_tensor.detach().cpu())

        pred_tensor = torch.cat(preds, dim=0)
        div_tensor = torch.cat(divs, dim=0) if compute_divergence and divs else None
        vort_tensor = torch.cat(vorts, dim=0) if compute_vorticity and vorts else None
        accel_tensor = torch.cat(accs, dim=0) if compute_acceleration and accs else None
        return pred_tensor, div_tensor, vort_tensor, accel_tensor

    # ------------------------------------------------------------------
    # Helpers
    def _find_rank_for_point(self, inputs: torch.Tensor) -> torch.Tensor:
        num_points = inputs.shape[0]
        ranks = torch.full((num_points,), -1, dtype=torch.long, device=inputs.device)
        for rank, domain in self.rank_domain_list:
            indices = self.layout.get_rank_indices(rank)
            mask = self._points_in_domain(inputs, domain, indices)
            ranks[mask] = rank
        if (ranks < 0).any():
            raise ValueError("Some points lie outside of the decomposed domain.")
        return ranks

    def _points_in_domain(self, points: torch.Tensor, domain: Domain, indices: Tuple[int, ...]) -> torch.Tensor:
        mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
        coord_offset = 0
        axis_shape = self.axis_shape
        if domain.time_dim == 1 and domain.time_bounds_list is not None:
            inclusive_upper = indices[-1] == axis_shape[-1] - 1
            mask &= self._within_bounds(points[:, 0], domain.time_bounds_list, inclusive_upper)
            coord_offset = 1

        spatial_bounds = domain.spatial_bounds_list
        for dim in range(domain.spatial_dim):
            inclusive_upper = indices[dim] == axis_shape[dim] - 1
            mask &= self._within_bounds(points[:, coord_offset + dim], spatial_bounds[dim], inclusive_upper)
        return mask

    @staticmethod
    def _within_bounds(values: torch.Tensor, bounds: Sequence[float], inclusive_upper: bool) -> torch.Tensor:
        lower, upper = bounds
        lower_mask = values >= lower
        upper_mask = values <= upper if inclusive_upper else values < upper
        return lower_mask & upper_mask

    @staticmethod
    def _extract_network_state(
        module: nn.Module, state_dict: Dict[str, torch.Tensor], rank: int
    ) -> Dict[str, torch.Tensor]:
        target_keys = set(module.state_dict().keys())
        if target_keys.issubset(state_dict.keys()):
            return {k: state_dict[k] for k in target_keys}

        prefixes = [
            "",
            "network.",
            "net.",
            "module.network.",
            "_forward_module.network.",
            f"networks.{rank}.",
            f"network_{rank}.",
        ]
        for prefix in prefixes:
            subset = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
            if subset and set(subset.keys()) == target_keys:
                return subset
        raise RuntimeError(f"Unable to match checkpoint keys for network rank {rank}.")

    @staticmethod
    def _compute_vorticity(
        grads_per_comp: List[torch.Tensor],
        coord_offset: int,
        spatial_dim: int,
    ) -> torch.Tensor:
        if spatial_dim == 2:
            dv_dx = grads_per_comp[1][:, coord_offset + 0]
            du_dy = grads_per_comp[0][:, coord_offset + 1]
            return (dv_dx - du_dy).unsqueeze(1)
        if spatial_dim == 3:
            du = grads_per_comp[0]
            dv = grads_per_comp[1]
            dw = grads_per_comp[2]
            omega_x = dw[:, coord_offset + 1] - dv[:, coord_offset + 2]
            omega_y = du[:, coord_offset + 2] - dw[:, coord_offset + 0]
            omega_z = dv[:, coord_offset + 0] - du[:, coord_offset + 1]
            return torch.stack([omega_x, omega_y, omega_z], dim=1)
        raise ValueError("Vorticity is only defined for spatial_dim >= 2.")
