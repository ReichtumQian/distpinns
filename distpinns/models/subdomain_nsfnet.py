from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ..data import PINNData, PINNDataset
from ..domain import DomainLayout
from .base_nsfnet import BaseNSFPINN
from .params import PINNParam


NeighborBatch = Tuple[torch.Tensor, torch.Tensor]


class SubDomain_NSFNet(BaseNSFPINN):
    """PINN defined on one sub-domain and trained in a distributed fashion."""

    def __init__(
        self,
        layer_dims: Sequence[int],
        layout: DomainLayout,
        pinn_param: PINNParam,
        pinn_data: PINNData,
        *,
        rank: Optional[int] = None,
        graphed: bool = True,
        communication_frequency: int = 1,
        activation: Optional[Union[str, torch.nn.Module]] = None,
        batch_size: int = 64,
        batch_obs_size: Optional[int] = None,
        batch_equ_size: Optional[int] = None,
        batch_ghost_size: Optional[int] = None,
        num_data_workers: int = 2,
        full_batch: bool = False,
    ) -> None:
        self.layout = layout
        self.rank = self._infer_rank() if rank is None else int(rank)
        self.communication_frequency = max(int(communication_frequency), 1)
        self.batch_size = max(int(batch_size), 1)
        self.full_batch = bool(full_batch)
        obs_len = max(int(pinn_data.obs_train_data.inputs.shape[0]), 1)
        equ_len = max(int(pinn_data.equ_data.shape[0]), 1)
        ghost_lengths = [int(tensor.shape[0]) for tensor in pinn_data.recv_ghost_layer_data_dict.values() if tensor.numel() > 0]
        ghost_len = ghost_lengths[0] if ghost_lengths else 0

        def _resolve_quota(value: Optional[int], default: int) -> int:
            target = int(value) if value is not None else default
            return max(target, 1)

        self.batch_equ = _resolve_quota(batch_equ_size, min(self.batch_size, equ_len))
        if self.full_batch:
            equ_batches = equ_len // self.batch_equ
            if equ_batches <= 0:
                raise ValueError(
                    f"full_batch=True requires equ_len >= batch_equ (equ_len={equ_len}, batch_equ={self.batch_equ})."
                )
            num_batches = int(equ_batches)

            if batch_obs_size is None:
                batch_obs = obs_len // num_batches
                if batch_obs <= 0:
                    raise ValueError(
                        f"full_batch=True requires obs_len >= num_batches (obs_len={obs_len}, num_batches={num_batches})."
                    )
                self.batch_obs = int(batch_obs)
            else:
                self.batch_obs = _resolve_quota(batch_obs_size, min(self.batch_size, obs_len))
                if obs_len < num_batches * self.batch_obs:
                    raise ValueError(
                        f"full_batch=True requires obs_len >= num_batches*batch_obs "
                        f"(obs_len={obs_len}, num_batches={num_batches}, batch_obs={self.batch_obs})."
                    )

            if ghost_len > 0:
                if batch_ghost_size is None:
                    batch_ghost = ghost_len // num_batches
                    if batch_ghost <= 0:
                        raise ValueError(
                            f"full_batch=True requires ghost_len >= num_batches "
                            f"(ghost_len={ghost_len}, num_batches={num_batches})."
                        )
                    self.batch_ghost = int(batch_ghost)
                else:
                    self.batch_ghost = _resolve_quota(batch_ghost_size, min(self.batch_size, ghost_len))
                    if ghost_len < num_batches * self.batch_ghost:
                        raise ValueError(
                            f"full_batch=True requires ghost_len >= num_batches*batch_ghost "
                            f"(ghost_len={ghost_len}, num_batches={num_batches}, batch_ghost={self.batch_ghost})."
                        )
            else:
                self.batch_ghost = 1

            self.full_batch_num_batches = int(num_batches)
        else:
            self.batch_obs = _resolve_quota(batch_obs_size, min(self.batch_size, obs_len))
            if ghost_len > 0:
                default_ghost = min(self.batch_size, ghost_len)
            else:
                default_ghost = 1
            self.batch_ghost = _resolve_quota(batch_ghost_size, default_ghost)
            self.full_batch_num_batches = 0
        self.num_data_workers = max(int(num_data_workers), 0)

        domain = layout.rank_domain_dict[self.rank]
        super().__init__(layer_dims, domain, pinn_param, pinn_data, graphed=graphed, activation=activation)

        self._train_dataset = PINNDataset(
            pinn_data,
            batch_obs=self.batch_obs,
            batch_equ=self.batch_equ,
            batch_ghost=self.batch_ghost,
            mode="train",
            wrap_around=not self.full_batch,
            num_batches=self.full_batch_num_batches if self.full_batch else None,
        )
        self._train_loader: Optional[DataLoader] = None
        self.recv_ghost_points = pinn_data.recv_ghost_layer_data_dict
        self.send_ghost_points = pinn_data.send_ghost_layer_data_dict
        self._ghost_payload_dim = self.prediction_dim + self.residual_dim
        self._last_communicated_global_step: Optional[int] = None

        self._recv_neighbor_ranks: List[int] = []
        self._recv_rank_to_slot: Dict[int, int] = {}
        self._recv_points_per_neighbor: int = 0
        self._recv_neighbor_is_time: List[bool] = []
        self._ghost_graph_sample: torch.Tensor = torch.empty(0)
        self._cached_neighbor_preds: Optional[torch.Tensor] = None
        self._cached_neighbor_residuals: Optional[torch.Tensor] = None

        self.cal_cont_res = self._cal_cont_res

        self._loss_history = {
            "loss_sum": [],
            "loss_obs": [],
            "loss_equ": [],
            "loss_ghost_u": [],
            "loss_ghost_p": [],
            "loss_ghost_p_s": [],
            "loss_ghost_p_t": [],
            "loss_ghost_r": [],
        }

    # ------------------------------------------------------------------
    # Lightning hooks
    def setup(self, stage: Optional[str]) -> None:  # type: ignore[override]
        super().setup(stage)
        device = self.device
        requires_grad = float(getattr(self.pinn_param, "lam_ghost_r", 1.0) or 0.0) != 0.0

        def _move_tensor(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device).clone().detach().requires_grad_(requires_grad)

        self.recv_ghost_points = {k: _move_tensor(v) for k, v in self.recv_ghost_points.items()}
        self.send_ghost_points = {k: _move_tensor(v) for k, v in self.send_ghost_points.items()}

        self._init_recv_neighbor_layout()
        self._build_ghost_graph_sample()
        self.configure_predict_ghost_graph(self._ghost_graph_sample)
        self._configure_training_graphs()

    # ------------------------------------------------------------------
    # Training / validation logic
    def training_step(self, batch, batch_idx: int):  # type: ignore[override]
        params, buffers = self._functional_state()

        if self._should_communicate():
            neighbor_outputs = self._communicate_ghost_layers(params, buffers)
            if neighbor_outputs is not None:
                self._cached_neighbor_preds, self._cached_neighbor_residuals = neighbor_outputs

        obs_inputs = batch["obs_inputs"].to(self.device, non_blocking=True)
        obs_targets = batch["obs_targets"].to(self.device, non_blocking=True)
        equ_inputs = batch["equ_inputs"].to(self.device, non_blocking=True).requires_grad_(True)
        ghost_points_batch = self._prepare_ghost_points(batch["ghost_inputs"])
        ghost_indices_batch = self._prepare_ghost_indices(batch["ghost_indices"])

        obs_loss = self.cal_obs_res(params, buffers, obs_inputs, obs_targets)
        pde_loss = self.cal_pde_res(params, buffers, equ_inputs)
        ghost_u_loss = torch.tensor(0.0, device=self.device)
        ghost_p_loss = torch.tensor(0.0, device=self.device)
        ghost_p_s_loss_raw = torch.tensor(0.0, device=self.device)
        ghost_p_t_loss_raw = torch.tensor(0.0, device=self.device)
        ghost_r_loss = torch.tensor(0.0, device=self.device)
        if (
            self._cached_neighbor_preds is not None
            and self._cached_neighbor_residuals is not None
            and self._cached_neighbor_preds.numel() > 0
            and self._cached_neighbor_residuals.numel() > 0
            and ghost_points_batch.numel() > 0
        ):
            self_preds, self_residuals = self.predict_ghost_values(params, buffers, ghost_points_batch)
            neighbor_preds = self._gather_neighbor_values(self._cached_neighbor_preds, ghost_indices_batch)
            neighbor_residuals = self._gather_neighbor_values(self._cached_neighbor_residuals, ghost_indices_batch)
            if neighbor_preds is not None and neighbor_residuals is not None:
                ghost_u_loss, ghost_p_s_loss_raw, ghost_p_t_loss_raw, ghost_r_loss = self.cal_cont_res(
                    self_preds,
                    self_residuals,
                    neighbor_preds,
                    neighbor_residuals,
                )

        p = self.pinn_param
        default_lam_ghost_p = float(p.lam_ghost_u)
        lam_ghost_p_s = default_lam_ghost_p if p.lam_ghost_p_s is None else float(p.lam_ghost_p_s)
        lam_ghost_p_t = default_lam_ghost_p if p.lam_ghost_p_t is None else float(p.lam_ghost_p_t)
        anchor_point = getattr(p, "anchor_point", None)
        if anchor_point is None and int(self.rank) == 0:
            lam_ghost_p_s = 0.0
            lam_ghost_p_t = 0.0
        elif self._is_anchor_spatial_rank():
            lam_ghost_p_s *= float(getattr(p, "lam_ghost_p_master_scale_s", 0.0))
            lam_ghost_p_t *= float(getattr(p, "lam_ghost_p_master_scale_t", 1.0))

        ghost_p_s_loss = ghost_p_s_loss_raw * lam_ghost_p_s
        ghost_p_t_loss = ghost_p_t_loss_raw * lam_ghost_p_t
        ghost_p_loss = ghost_p_s_loss + ghost_p_t_loss
        loss = (
            p.lam_obs * obs_loss
            + p.lam_equ * pde_loss
            + p.lam_ghost_u * ghost_u_loss
            + ghost_p_s_loss
            + ghost_p_t_loss
            + p.lam_ghost_r * ghost_r_loss
        )

        self.log_dict(
            {
                "train_loss": loss,
                "loss_obs": obs_loss,
                "loss_equ": pde_loss,
                "loss_ghost_u": ghost_u_loss,
                "loss_ghost_p": ghost_p_loss,
                "loss_ghost_p_s": ghost_p_s_loss,
                "loss_ghost_p_t": ghost_p_t_loss,
                "loss_ghost_r": ghost_r_loss,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )
        self._record_loss_history(
            loss,
            obs_loss,
            pde_loss,
            ghost_u_loss,
            ghost_p_loss,
            ghost_p_s_loss,
            ghost_p_t_loss,
            ghost_r_loss,
        )
        return loss

    def validation_step(self, batch, batch_idx: int):  # type: ignore[override]
        if self.obs_eval_inputs.numel() == 0:
            loss = torch.tensor(0.0, device=self.device)
        else:
            preds = self.forward(self.obs_eval_inputs)
            velocities = preds[:, : self.spatial_dim]
            targets = self.obs_eval_targets[:, : self.spatial_dim]
            loss = F.mse_loss(velocities, targets)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=False)
        return loss

    def train_dataloader(self) -> DataLoader:  # type: ignore[override]
        if self._train_loader is None:
            self._train_loader = DataLoader(
                self._train_dataset,
                batch_size=None,
                shuffle=not self.full_batch,
                num_workers=self.num_data_workers,
                pin_memory=True,
                persistent_workers=self.num_data_workers > 0,
            )
        return self._train_loader

    def val_dataloader(self) -> DataLoader:  # type: ignore[override]
        dataset = TensorDataset(torch.zeros(1))
        return DataLoader(dataset, batch_size=1)

    def _is_anchor_spatial_rank(self) -> bool:
        anchor_point = getattr(self.pinn_param, "anchor_point", None)
        if anchor_point is None:
            return False
        if len(anchor_point) != self.spatial_dim:
            raise ValueError(f"anchor_point must have length {self.spatial_dim} for spatial_dim={self.spatial_dim}.")
        bounds = self.domain.spatial_bounds_list
        for dim, value in enumerate(anchor_point):
            lower, upper = bounds[dim]
            if not (lower <= float(value) <= upper):
                return False
        return True

    def _cal_cont_res(
        self,
        self_preds: torch.Tensor,
        self_residuals: torch.Tensor,
        neighbor_preds: torch.Tensor,
        neighbor_residuals: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_u = torch.tensor(0.0, device=self.device)
        loss_p_s = torch.tensor(0.0, device=self.device)
        loss_p_t = torch.tensor(0.0, device=self.device)
        loss_r = torch.tensor(0.0, device=self.device)
        if (
            self_preds.numel() == 0
            or self_residuals.numel() == 0
            or neighbor_preds.numel() == 0
            or neighbor_residuals.numel() == 0
        ):
            return loss_u, loss_p_s, loss_p_t, loss_r

        num_neighbors = self_preds.shape[0]
        for slot in range(num_neighbors):
            my_pred = self_preds[slot]
            nbr_pred = neighbor_preds[slot]
            my_res = self_residuals[slot]
            nbr_res = neighbor_residuals[slot]
            if my_pred.numel() == 0 or nbr_pred.numel() == 0:
                continue
            vel_slice = slice(0, self.spatial_dim)
            pressure_slice = slice(self.spatial_dim, self.spatial_dim + 1)
            scales = getattr(self.pinn_param, "lam_ghost_u_scale", None)
            loss_u = loss_u + self._weighted_velocity_mse(
                my_pred[:, vel_slice],
                nbr_pred[:, vel_slice],
                scales,
                name="lam_ghost_u_scale",
            )
            loss_p = F.mse_loss(my_pred[:, pressure_slice], nbr_pred[:, pressure_slice])
            if slot < len(self._recv_neighbor_is_time) and self._recv_neighbor_is_time[slot]:
                loss_p_t = loss_p_t + loss_p
            else:
                loss_p_s = loss_p_s + loss_p
            loss_r = loss_r + F.mse_loss(my_res, nbr_res)
        return loss_u, loss_p_s, loss_p_t, loss_r

    def _record_loss_history(
        self,
        loss: torch.Tensor,
        obs_loss: torch.Tensor,
        equ_loss: torch.Tensor,
        ghost_u_loss: torch.Tensor,
        ghost_p_loss: torch.Tensor,
        ghost_p_s_loss: torch.Tensor,
        ghost_p_t_loss: torch.Tensor,
        ghost_r_loss: torch.Tensor,
    ) -> None:
        def _to_float(value: torch.Tensor) -> float:
            return float(value.detach().cpu().item())

        self._loss_history["loss_sum"].append(_to_float(loss))
        self._loss_history["loss_obs"].append(_to_float(obs_loss))
        self._loss_history["loss_equ"].append(_to_float(equ_loss))
        self._loss_history["loss_ghost_u"].append(_to_float(ghost_u_loss))
        self._loss_history["loss_ghost_p"].append(_to_float(ghost_p_loss))
        self._loss_history["loss_ghost_p_s"].append(_to_float(ghost_p_s_loss))
        self._loss_history["loss_ghost_p_t"].append(_to_float(ghost_p_t_loss))
        self._loss_history["loss_ghost_r"].append(_to_float(ghost_r_loss))

    def get_training_history(self) -> Dict[str, List[float]]:
        return {key: list(values) for key, values in self._loss_history.items()}

    # ------------------------------------------------------------------
    # Ghost communication
    def _communicate_ghost_layers(
        self,
        params,
        buffers,
    ) -> Optional[NeighborBatch]:
        if not self._distributed_available():
            return None
        neighbor_outputs: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        if not self.send_ghost_points and not self.recv_ghost_points:
            return None

        ops: List[dist.P2POp] = []
        recv_buffers: Dict[int, torch.Tensor] = {}
        send_residuals = float(getattr(self.pinn_param, "lam_ghost_r", 1.0) or 0.0) != 0.0

        for neighbor, points in self.send_ghost_points.items():
            if points.numel() == 0:
                continue
            if send_residuals:
                preds = self.net_func(params, buffers, points)
                residuals = self._compute_pde_residuals(preds, points)
                payload = torch.cat([preds.detach(), residuals.detach()], dim=1).contiguous()
            else:
                preds = self.net_func(params, buffers, points.detach())
                residuals = torch.zeros((points.shape[0], self.residual_dim), device=self.device, dtype=points.dtype)
                payload = torch.cat([preds.detach(), residuals], dim=1).contiguous()
            ops.append(dist.P2POp(dist.isend, payload, peer=neighbor, tag=self.rank))

        for neighbor, points in self.recv_ghost_points.items():
            if points.numel() == 0:
                continue
            buffer = torch.empty((points.shape[0], self._ghost_payload_dim), device=self.device, dtype=points.dtype)
            recv_buffers[neighbor] = buffer
            ops.append(dist.P2POp(dist.irecv, buffer, peer=neighbor, tag=neighbor))

        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

        for neighbor, buffer in recv_buffers.items():
            preds, residuals = torch.split(buffer, [self.prediction_dim, self.residual_dim], dim=1)
            neighbor_outputs[neighbor] = (preds, residuals)

        if not neighbor_outputs:
            return None
        return self._stack_neighbor_outputs(neighbor_outputs)

    def _should_communicate(self) -> bool:
        if not self._distributed_available():
            return False
        if not self.send_ghost_points and not self.recv_ghost_points:
            return False
        step = int(self.global_step)
        if self._last_communicated_global_step == step:
            return False
        if step % self.communication_frequency != 0:
            return False
        self._last_communicated_global_step = step
        return True

    # ------------------------------------------------------------------
    # Ghost layout helpers
    def _prepare_ghost_points(self, ghost_inputs: Dict[int, torch.Tensor]) -> torch.Tensor:
        dtype = self._resolve_training_dtype()
        device = self.device
        requires_grad = float(getattr(self.pinn_param, "lam_ghost_r", 1.0) or 0.0) != 0.0
        num_neighbors = len(self._recv_neighbor_ranks)
        if num_neighbors == 0 or self.batch_ghost <= 0:
            return torch.zeros((0, 0, self.input_dim), device=device, dtype=dtype).requires_grad_(requires_grad)
        batches = []
        for rank in self._recv_neighbor_ranks:
            tensor = ghost_inputs.get(rank)
            if tensor is None:
                raise KeyError(f"Missing ghost inputs for neighbor rank {rank}.")
            moved = tensor.to(device, non_blocking=True)
            batches.append(moved)
        stacked = torch.stack(batches, dim=0)
        return stacked.clone().detach().requires_grad_(requires_grad)

    def _prepare_ghost_indices(self, ghost_indices: Dict[int, torch.Tensor]) -> torch.Tensor:
        device = self.device
        num_neighbors = len(self._recv_neighbor_ranks)
        if num_neighbors == 0 or self.batch_ghost <= 0:
            return torch.zeros((0, 0), device=device, dtype=torch.long)
        batches = []
        for rank in self._recv_neighbor_ranks:
            tensor = ghost_indices.get(rank)
            if tensor is None:
                raise KeyError(f"Missing ghost indices for neighbor rank {rank}.")
            moved = tensor.to(device, non_blocking=True).long()
            batches.append(moved)
        return torch.stack(batches, dim=0)

    def _gather_neighbor_values(
        self, cache: Optional[torch.Tensor], indices: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if cache is None or cache.numel() == 0 or indices.numel() == 0:
            return None
        gathered = []
        for slot in range(cache.shape[0]):
            gathered.append(cache[slot].index_select(0, indices[slot]))
        return torch.stack(gathered, dim=0)

    def _init_recv_neighbor_layout(self) -> None:
        valid_neighbors = [(rank, points) for rank, points in self.recv_ghost_points.items() if points.numel() > 0]
        if not valid_neighbors:
            self._recv_neighbor_ranks = []
            self._recv_rank_to_slot = {}
            self._recv_points_per_neighbor = 0
            self._recv_neighbor_is_time = []
            return

        num_points = valid_neighbors[0][1].shape[0]
        for rank, points in valid_neighbors:
            if points.shape[0] != num_points:
                raise ValueError(
                    "All recv ghost layers must contain the same number of points when CUDA graphs are enabled."
                )
        sorted_ranks = sorted(rank for rank, _ in valid_neighbors)
        self._recv_neighbor_ranks = sorted_ranks
        self._recv_rank_to_slot = {rank: idx for idx, rank in enumerate(sorted_ranks)}
        self._recv_points_per_neighbor = num_points
        my_indices = self.layout.get_rank_indices(self.rank)
        is_time_flags: List[bool] = []
        for neighbor_rank in sorted_ranks:
            if self.domain.time_dim != 1:
                is_time_flags.append(False)
                continue
            neighbor_indices = self.layout.get_rank_indices(neighbor_rank)
            if len(neighbor_indices) != len(my_indices) or len(my_indices) == 0:
                is_time_flags.append(False)
                continue
            same_space = all(int(my_indices[i]) == int(neighbor_indices[i]) for i in range(len(my_indices) - 1))
            adjacent_time = abs(int(my_indices[-1]) - int(neighbor_indices[-1])) == 1
            is_time_flags.append(bool(same_space and adjacent_time))
        self._recv_neighbor_is_time = is_time_flags

    def _build_ghost_graph_sample(self) -> None:
        dtype = self._resolve_training_dtype()
        device = self.device
        requires_grad = float(getattr(self.pinn_param, "lam_ghost_r", 1.0) or 0.0) != 0.0
        num_neighbors = len(self._recv_neighbor_ranks)
        if num_neighbors == 0 or self.batch_ghost <= 0:
            self._ghost_graph_sample = torch.zeros(
                (0, 0, self.input_dim), device=device, dtype=dtype
            ).requires_grad_(requires_grad)
            return
        sample = torch.zeros((num_neighbors, self.batch_ghost, self.input_dim), device=device, dtype=dtype)
        self._ghost_graph_sample = sample.requires_grad_(requires_grad)

    def _stack_neighbor_outputs(
        self, neighbor_outputs: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    ) -> Optional[NeighborBatch]:
        num_neighbors = len(self._recv_neighbor_ranks)
        num_points = self._recv_points_per_neighbor
        if num_neighbors == 0 or num_points == 0:
            return None
        sample_pred, sample_res = next(iter(neighbor_outputs.values()))
        preds_batch = torch.zeros(
            (num_neighbors, num_points, self.prediction_dim), device=sample_pred.device, dtype=sample_pred.dtype
        )
        res_batch = torch.zeros(
            (num_neighbors, num_points, self.residual_dim), device=sample_res.device, dtype=sample_res.dtype
        )
        for rank, slot in self._recv_rank_to_slot.items():
            outputs = neighbor_outputs.get(rank)
            if outputs is None:
                continue
            pred, res = outputs
            if pred.shape[0] != num_points or res.shape[0] != num_points:
                raise ValueError("Neighbor outputs must share the same number of ghost points per neighbor.")
            preds_batch[slot].copy_(pred)
            res_batch[slot].copy_(res)
        return preds_batch, res_batch

    def _configure_training_graphs(self) -> None:
        dtype = self._resolve_training_dtype()
        obs_inputs = torch.zeros((self.batch_obs, self.input_dim), device=self.device, dtype=dtype)
        target_dim = (
            self.pinn_data.obs_train_data.targets.shape[1]
            if self.pinn_data.obs_train_data.targets.dim() == 2
            else self.prediction_dim
        )
        target_dtype = (
            self.pinn_data.obs_train_data.targets.dtype
            if self.pinn_data.obs_train_data.targets.numel() > 0
            else dtype
        )
        obs_targets = torch.zeros((self.batch_obs, target_dim), device=self.device, dtype=target_dtype)
        equ_inputs = torch.zeros((self.batch_equ, self.input_dim), device=self.device, dtype=dtype).requires_grad_(True)
        super().configure_training_graphs(obs_inputs, obs_targets, equ_inputs)

    def _resolve_training_dtype(self) -> torch.dtype:
        if self.pinn_data.obs_train_data.inputs.numel() > 0:
            return self.pinn_data.obs_train_data.inputs.dtype
        if self.pinn_data.equ_data.numel() > 0:
            return self.pinn_data.equ_data.dtype
        if self.pinn_data.recv_ghost_layer_data_dict:
            tensor = next(iter(self.pinn_data.recv_ghost_layer_data_dict.values()))
            if tensor.numel() > 0:
                return tensor.dtype
        return torch.float32

    # ------------------------------------------------------------------
    # Utilities
    def _distributed_available(self) -> bool:
        return dist.is_available() and dist.is_initialized()

    @staticmethod
    def _infer_rank() -> int:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return 0
