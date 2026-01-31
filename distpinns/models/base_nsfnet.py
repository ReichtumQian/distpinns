from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.func import functional_call

from ..data import PINNData
from ..domain import Domain
from .feed_forward import FeedForwardNet
from .gradient_fn import gradient
from .graphed import make_graphed_callables
from .params import PINNParam


TensorDict = OrderedDict[str, torch.Tensor]


class BaseNSFPINN(pl.LightningModule):
    """Base class containing shared NS-F PINN logic decoupled from distribution."""

    def __init__(
        self,
        layer_dims: Sequence[int],
        domain: Domain,
        pinn_param: PINNParam,
        pinn_data: PINNData,
        *,
        graphed: bool = True,
        activation: Optional[Union[str, torch.nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.pinn_param = pinn_param
        self.pinn_data = pinn_data
        self._use_cuda_graphs = bool(graphed)

        self.spatial_dim = domain.spatial_dim
        self.time_dim = domain.time_dim
        self.input_dim = domain.total_dim
        self.output_dim = self.spatial_dim + 1  # velocities + pressure
        if layer_dims[0] != self.input_dim:
            raise ValueError(f"layer_dims[0]={layer_dims[0]} does not match domain dimension {self.input_dim}.")
        if layer_dims[-1] != self.output_dim:
            raise ValueError(f"layer_dims[-1]={layer_dims[-1]} does not match output dim {self.output_dim}.")

        self.network = FeedForwardNet(layer_dims, activation=activation)

        self.obs_eval_inputs = pinn_data.obs_eval_data.inputs
        self.obs_eval_targets = pinn_data.obs_eval_data.targets

        self.prediction_dim = self.output_dim
        self.residual_dim = self.spatial_dim + 1  # momentum components + continuity

        # CUDA graph-aware callables (populated in setup)
        self.net_func = self._net_func
        self.cal_obs_res = self._cal_obs_res
        self.cal_pde_res = self._cal_pde_res
        self.predict_ghost_values = self._predict_ghost_values
        self._validate_velocity_scales(getattr(self.pinn_param, "lam_obs_scale", None), name="lam_obs_scale")
        self._validate_velocity_scales(getattr(self.pinn_param, "lam_ghost_u_scale", None), name="lam_ghost_u_scale")

    # ------------------------------------------------------------------
    def setup(self, stage: Optional[str]) -> None:  # type: ignore[override]
        device = self.device
        self.network = self.network.to(device)

        def _move_tensor(tensor: torch.Tensor, *, requires_grad: bool = False) -> torch.Tensor:
            t = tensor.to(device)
            if requires_grad:
                return t.clone().detach().requires_grad_(True)
            return t

        self.obs_eval_inputs = _move_tensor(self.obs_eval_inputs, requires_grad=True)
        self.obs_eval_targets = _move_tensor(self.obs_eval_targets)

        self._reset_function_handles()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self._net_func(None, None, inputs)

    # ------------------------------------------------------------------
    # Optimization
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.pinn_param.learning_rate)
        scheduler_name = (self.pinn_param.lr_scheduler or "").lower()
        if not scheduler_name:
            return optimizer

        def resolve_t_max() -> int:
            if self.pinn_param.lr_t_max is not None:
                return int(self.pinn_param.lr_t_max)
            if self.trainer is not None and self.trainer.max_epochs is not None:
                return int(self.trainer.max_epochs)
            raise ValueError("lr_t_max must be set for cosine or linear schedulers when trainer.max_epochs is None.")

        if scheduler_name == "steplr":
            step_size = int(self.pinn_param.lr_step_size or 1000)
            if step_size <= 0:
                raise ValueError("lr_step_size must be positive for StepLR.")
            gamma = float(self.pinn_param.lr_gamma)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        if scheduler_name == "reducelronplateau":
            patience = int(self.pinn_param.lr_patience or 200)
            if patience <= 0:
                raise ValueError("lr_patience must be positive for ReduceLROnPlateau.")
            factor = float(self.pinn_param.lr_gamma)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience, factor=factor)
            return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "train_loss"}

        if scheduler_name == "cosine":
            t_max = resolve_t_max()
            if t_max <= 0:
                raise ValueError("lr_t_max must be positive for cosine scheduler.")
            eta_min = float(self.pinn_param.lr_eta_min)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        if scheduler_name == "linear":
            t_max = resolve_t_max()
            if t_max <= 0:
                raise ValueError("lr_t_max must be positive for linear scheduler.")
            min_factor = max(float(self.pinn_param.lr_min_factor), 0.0)

            def lr_lambda(epoch: int) -> float:
                progress = min(max(epoch, 0), t_max) / float(t_max)
                return max(min_factor, 1.0 - progress * (1.0 - min_factor))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        raise ValueError(f"Unsupported lr_scheduler: {self.pinn_param.lr_scheduler}")

    def on_fit_start(self) -> None:  # type: ignore[override]
        self._resolve_lr_warmup_steps()

    def on_before_optimizer_step(self, optimizer) -> None:  # type: ignore[override]
        """Apply optional step-based learning rate warmup."""

        warmup_steps = self._resolve_lr_warmup_steps()
        if warmup_steps <= 0:
            return

        step = int(self.global_step)
        if step >= warmup_steps:
            return

        start_factor = float(getattr(self.pinn_param, "lr_warmup_start_factor", 0.0) or 0.0)
        start_factor = max(0.0, min(start_factor, 1.0))
        progress = float(step + 1) / float(warmup_steps)
        factor = start_factor + (1.0 - start_factor) * progress

        for group in optimizer.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = group.get("lr", 0.0)
            group["lr"] = float(group["initial_lr"]) * factor

    def _resolve_lr_warmup_steps(self) -> int:
        cached = getattr(self, "_lr_warmup_steps_resolved", None)
        if isinstance(cached, int):
            return cached

        warmup_fraction = float(getattr(self.pinn_param, "lr_warmup_fraction", 0.0) or 0.0)

        resolved = 0
        if warmup_fraction > 0.0:
            warmup_fraction = min(max(warmup_fraction, 0.0), 1.0)
            total_steps = None
            if self.trainer is not None:
                total_steps = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
            if total_steps and total_steps > 0:
                resolved = int(round(warmup_fraction * total_steps))
            else:
                resolved = 0
        else:
            resolved = 0

        resolved = max(int(resolved), 0)
        self._lr_warmup_steps_resolved = resolved
        return resolved

    # ------------------------------------------------------------------
    # Helpers for subclasses
    def configure_predict_ghost_graph(self, sample_points: torch.Tensor) -> None:
        """Enable CUDA graph capture for ``predict_ghost_values`` if possible."""

        self.predict_ghost_values = self._predict_ghost_values
        if sample_points.numel() == 0:
            if self._use_cuda_graphs:
                print(f"[{self.__class__.__name__}] Skip ghost graph capture: empty sample.")
            return
        if not self._graph_available():
            if self._use_cuda_graphs:
                print(f"[{self.__class__.__name__}] CUDA graph unavailable; ghost prediction stays eager.")
            return
        params, buffers = self._functional_state()
        self.predict_ghost_values = make_graphed_callables(
            self._predict_ghost_values,
            params,
            buffers,
            sample_points,
        )
        print(
            f"[{self.__class__.__name__}] Captured CUDA graph for ghost predictions with sample shape "
            f"{tuple(sample_points.shape)}."
        )

    def configure_training_graphs(
        self,
        sample_obs_inputs: torch.Tensor,
        sample_obs_targets: torch.Tensor,
        sample_equ_inputs: torch.Tensor,
    ) -> None:
        """Capture CUDA graphs for batched observation/PDE residuals."""

        self.cal_obs_res = self._cal_obs_res
        self.cal_pde_res = self._cal_pde_res
        if (
            sample_obs_inputs.numel() == 0
            or sample_obs_targets.numel() == 0
            or sample_equ_inputs.numel() == 0
            or not self._graph_available()
        ):
            if self._use_cuda_graphs:
                print(
                    f"[{self.__class__.__name__}] Skip obs/pde graph capture "
                    "(missing samples or CUDA graphs unavailable)."
                )
            return
        params, buffers = self._functional_state()
        self.cal_obs_res = make_graphed_callables(
            self._cal_obs_res,
            params,
            buffers,
            sample_obs_inputs,
            sample_obs_targets,
        )
        self.cal_pde_res = make_graphed_callables(
            self._cal_pde_res,
            params,
            buffers,
            sample_equ_inputs,
        )
        print(
            f"[{self.__class__.__name__}] Captured CUDA graphs for obs/pde residuals "
            f"(batch={sample_obs_inputs.shape[0]}, dim={sample_obs_inputs.shape[1]})."
        )

    # ------------------------------------------------------------------
    # Residual helpers
    def _validate_velocity_scales(self, scales: Optional[tuple[float, ...]], *, name: str) -> None:
        if scales is None:
            return
        if len(scales) != self.spatial_dim:
            raise ValueError(f"{name} must have length {self.spatial_dim} (got {len(scales)}).")
        if any(float(v) < 0.0 for v in scales):
            raise ValueError(f"{name} must be non-negative.")
        if sum(float(v) for v in scales) == 0.0:
            raise ValueError(f"{name} must not sum to zero.")

    def _weighted_velocity_mse(
        self,
        pred_velocities: torch.Tensor,
        target_velocities: torch.Tensor,
        scales: Optional[tuple[float, ...]],
        *,
        name: str,
    ) -> torch.Tensor:
        """Return a scalar MSE over velocity components with optional per-component scaling.

        When scales is None, this matches ``F.mse_loss(pred_velocities, target_velocities)``.
        When scales is provided, it must have length ``spatial_dim``; the returned loss equals
        ``sum_i scales[i] * mse_i / spatial_dim`` where mse_i is the per-component MSE.
        """

        if scales is None:
            return F.mse_loss(pred_velocities, target_velocities)
        self._validate_velocity_scales(scales, name=name)
        diff = pred_velocities - target_velocities
        mse_per_comp = diff.square().mean(dim=0)
        weighted = torch.zeros((), device=pred_velocities.device, dtype=pred_velocities.dtype)
        for comp, scale in enumerate(scales):
            weighted = weighted + mse_per_comp[comp] * float(scale)
        return weighted / float(self.spatial_dim)

    def _cal_obs_res(
        self,
        params: TensorDict,
        buffers: TensorDict,
        obs_inputs: torch.Tensor,
        obs_targets: torch.Tensor,
    ) -> torch.Tensor:
        if obs_inputs.numel() == 0 or obs_targets.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        outputs = self._net_func(params, buffers, obs_inputs, apply_anchor=False)
        velocities = outputs[:, : self.spatial_dim]
        targets = obs_targets[:, : self.spatial_dim]
        scales = getattr(self.pinn_param, "lam_obs_scale", None)
        return self._weighted_velocity_mse(velocities, targets, scales, name="lam_obs_scale")

    def _cal_pde_res(self, params: TensorDict, buffers: TensorDict, equ_inputs: torch.Tensor) -> torch.Tensor:
        if equ_inputs.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        outputs = self._net_func(params, buffers, equ_inputs, apply_anchor=False)
        residuals = self._compute_pde_residuals(outputs, equ_inputs)
        zeros = torch.zeros_like(residuals)
        return F.mse_loss(residuals, zeros)

    def _predict_ghost_values(
        self, params: TensorDict, buffers: TensorDict, recv_points_batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if recv_points_batch.numel() == 0:
            zeros_pred = torch.zeros(
                (0, 0, self.prediction_dim), device=self.device, dtype=recv_points_batch.dtype
            )
            zeros_res = torch.zeros(
                (0, 0, self.residual_dim), device=self.device, dtype=recv_points_batch.dtype
            )
            return zeros_pred, zeros_res

        num_neighbors, num_points, _ = recv_points_batch.shape
        flat_points = recv_points_batch.reshape(num_neighbors * num_points, self.input_dim)
        outputs = self.net_func(params, buffers, flat_points)
        lam_ghost_r = float(getattr(self.pinn_param, "lam_ghost_r", 1.0) or 0.0)
        if lam_ghost_r == 0.0:
            residuals = torch.zeros(
                (flat_points.shape[0], self.residual_dim), device=self.device, dtype=outputs.dtype
            )
        else:
            residuals = self._compute_pde_residuals(outputs, flat_points)
        preds = outputs.reshape(num_neighbors, num_points, self.prediction_dim)
        res = residuals.reshape(num_neighbors, num_points, self.residual_dim)
        return preds, res

    # ------------------------------------------------------------------
    # CUDA graph helpers
    def _reset_function_handles(self) -> None:
        self.net_func = self._net_func
        self.cal_obs_res = self._cal_obs_res
        self.cal_pde_res = self._cal_pde_res
        self.predict_ghost_values = self._predict_ghost_values

    def _graph_available(self) -> bool:
        return self._use_cuda_graphs and torch.cuda.is_available() and self.device.type == "cuda"

    # ------------------------------------------------------------------
    # Core calculations
    def _net_func(self, params: TensorDict, buffers: TensorDict, inputs: torch.Tensor, apply_anchor: bool = True) -> torch.Tensor:
        """Forward pass with optional pressure gauge fixing on the anchor-point (master) rank.

        When apply_anchor is False, this skips the anchor-point forward pass. This is useful for observation/PDE losses
        that are invariant to a pressure gauge shift.
        """

        def call_network(tensor: torch.Tensor) -> torch.Tensor:
            if params is None or buffers is None:
                return self.network(tensor)
            return functional_call(self.network, (params, buffers), (tensor,))

        outputs = call_network(inputs)
        if not apply_anchor:
            return outputs

        p = self.pinn_param
        anchor_point = getattr(p, "anchor_point", None)
        if anchor_point is None:
            return outputs
        if len(anchor_point) != self.spatial_dim:
            raise ValueError(f"anchor_point must have length {self.spatial_dim} for spatial_dim={self.spatial_dim}.")

        spatial_bounds = self.domain.spatial_bounds_list
        for dim, value in enumerate(anchor_point):
            lower, upper = spatial_bounds[dim]
            if not (lower <= float(value) <= upper):
                return outputs

        ref_inputs = inputs.clone()
        coord_offset = 1 if self.time_dim == 1 else 0
        for dim, value in enumerate(anchor_point):
            ref_inputs[:, coord_offset + dim] = float(value)

        ref_outputs = call_network(ref_inputs)
        pressure = outputs[:, -1:] - ref_outputs[:, -1:] + float(getattr(p, "anchor_p", 0.0))
        return torch.cat([outputs[:, :-1], pressure], dim=1)

    def _functional_state(self) -> Tuple[TensorDict, TensorDict]:
        params = OrderedDict((name, param) for name, param in self.network.named_parameters())
        buffers = OrderedDict((name, buf) for name, buf in self.network.named_buffers())
        return params, buffers

    def _compute_pde_residuals(self, net_outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        if not inputs.requires_grad:
            raise RuntimeError("PDE residuals require collocation points with requires_grad=True.")

        velocities = net_outputs[:, : self.spatial_dim]
        pressure = net_outputs[:, -1:]
        coord_offset = 1 if self.time_dim == 1 else 0

        def grad_wrt_inputs(value: torch.Tensor) -> torch.Tensor:
            grads = gradient(value, inputs, create_graph=True)
            if not grads:
                return torch.zeros_like(inputs)
            return grads[0]

        vel_time_grads = []
        vel_spatial_grads = []
        vel_laplacians = []

        for comp in range(self.spatial_dim):
            field = velocities[:, comp : comp + 1]
            total_grads = grad_wrt_inputs(field)
            if self.time_dim == 1:
                vel_time = total_grads[:, :1]
            else:
                vel_time = torch.zeros_like(field)

            spatial_first = []
            for axis in range(self.spatial_dim):
                grad_axis = total_grads[:, coord_offset + axis : coord_offset + axis + 1]
                spatial_first.append(grad_axis)
            lap = torch.zeros_like(field)
            for axis, first in enumerate(spatial_first):
                second_grads = grad_wrt_inputs(first)
                lap = lap + second_grads[:, coord_offset + axis : coord_offset + axis + 1]

            vel_time_grads.append(vel_time)
            vel_spatial_grads.append(spatial_first)
            vel_laplacians.append(lap)

        pressure_grad_full = grad_wrt_inputs(pressure)
        pressure_grads = [
            pressure_grad_full[:, coord_offset + axis : coord_offset + axis + 1] for axis in range(self.spatial_dim)
        ]

        reynolds = self.pinn_param.reynolds_number
        if reynolds <= 0.0:
            raise ValueError("reynolds_number must be positive.")
        inv_re = 1.0 / reynolds

        momentum_residuals = []
        for comp in range(self.spatial_dim):
            convective = torch.zeros_like(velocities[:, comp : comp + 1])
            for axis in range(self.spatial_dim):
                convective = convective + velocities[:, axis : axis + 1] * vel_spatial_grads[comp][axis]
            residual = vel_time_grads[comp] + convective + pressure_grads[comp] - inv_re * vel_laplacians[comp]
            momentum_residuals.append(residual)

        continuity = torch.zeros_like(pressure)
        for comp in range(self.spatial_dim):
            continuity = continuity + vel_spatial_grads[comp][comp]

        residuals = torch.cat(momentum_residuals + [continuity], dim=1)
        return residuals


__all__ = ["BaseNSFPINN"]
