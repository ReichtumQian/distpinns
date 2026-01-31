from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import List

import pytorch_lightning as pl
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distpinns.data import PINNDataBuilder, PINNDataBuilderConfig
from distpinns.domain import DomainLayout
from distpinns.models import Global_NSFNet, PINNParam, SubDomain_NSFNet
from distpinns.utils import CustomPrintCallback
from examples.cylinder_3D.utils import (
    CYLINDER_CENTER,
    CYLINDER_RADIUS,
    build_domain,
    build_layer_dims,
    compute_velocity_rel_l2,
    filter_collocation_points_outside_cylinder,
    load_dataset,
    sample_cylinder_collocation_points,
)
from examples.utils import (
    cleanup_distributed,
    distributed_barrier,
    get_local_rank,
    get_world_info,
    get_world_size,
    init_distributed_if_needed,
    load_and_aggregate_histories,
    resolve_per_rank_batch_size,
    save_rank_history,
)

NUM_EQU_POINTS = 600000
NUM_OBS_TRAIN_POINTS = 100000
NUM_OBS_EVAL_POINTS = 1000
DEFAULT_OUTPUT_DIR = (Path(__file__).resolve().parent / "runs").resolve()
DEFAULT_RUN_NAME = "cylinder3d"


def _inclusive_upper_mask(layout: DomainLayout, rank: int) -> List[bool]:
    axis_shape = layout.axis_partition_shape()
    indices = layout.get_rank_indices(rank)
    mask: List[bool] = []
    if layout.global_domain.time_dim == 1:
        time_axis = len(axis_shape) - 1
        mask.append(indices[time_axis] == axis_shape[time_axis] - 1)
    for dim in range(layout.global_domain.spatial_dim):
        mask.append(indices[dim] == axis_shape[dim] - 1)
    return mask


def _ensure_per_rank_collocation_points(
    points: torch.Tensor,
    layout: DomainLayout,
    per_rank_requirement: int,
    base_seed: int,
    *,
    cylinder_center: tuple[float, float] | None = None,
    cylinder_radius: float | None = None,
) -> torch.Tensor:
    pool = points
    for rank in range(layout.num_ranks):
        domain = layout.rank_domain_dict[rank]
        inclusive_mask = _inclusive_upper_mask(layout, rank)
        mask = domain.filter_points(pool, inclusive_upper=inclusive_mask)
        available = int(mask.sum().item())
        if available >= per_rank_requirement:
            continue
        needed = per_rank_requirement - available
        if cylinder_center is not None and cylinder_radius is not None:
            extras = sample_cylinder_collocation_points(
                domain,
                needed,
                center=cylinder_center,
                radius=cylinder_radius,
                base_seed=base_seed + rank * 104729,
            )
        else:
            extras = domain.sample_points(
                needed,
                seed=base_seed + rank * 104729,
            )
        pool = torch.cat([pool, extras], dim=0)
    return pool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed PINN example for the 3D cylinder wake dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--data-cache", type=Path, default=None, help="Path to cached tensor dataset (.pt).")
    parser.add_argument("--start-index", type=int, default=None, help="First CSV snapshot index to include.")
    parser.add_argument("--end-index", type=int, default=None, help="Last CSV snapshot index to include.")
    parser.add_argument("--max-snapshots", type=int, default=None, help="Limit number of CSV snapshots.")
    parser.add_argument("--t0-index", type=int, default=601, help="Snapshot index treated as t=0.")
    parser.add_argument("--dt", type=float, default=0.15, help="Time delta between snapshots.")
    parser.add_argument("--regenerate-cache", action="store_true", help="Rebuild tensor cache even if present.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-epochs", type=int, default=25000)
    parser.add_argument(
        "--gradient-clip-val",
        type=float,
        default=1.0,
        help="Gradient clipping value (default: 1.0; set <=0 to disable).",
    )
    parser.add_argument(
        "--gradient-clip-algorithm",
        choices=["norm", "value"],
        default="norm",
        help="Gradient clipping algorithm used by PyTorch Lightning (default: norm).",
    )
    parser.add_argument(
        "--full-batch",
        dest="full_batch",
        action="store_true",
        default=True,
        help="Enable full-batch updates via gradient accumulation (default: enabled).",
    )
    parser.add_argument(
        "--no-full-batch",
        dest="full_batch",
        action="store_false",
        help="Disable full-batch updates (revert to wrap-around mini-batch training).",
    )
    parser.add_argument("--spatial-splits", type=int, nargs=3, default=[1, 1, 1], help="Splits along x, y, z.")
    parser.add_argument("--time-splits", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=200)
    parser.add_argument("--hidden-layers", type=int, default=8)
    parser.add_argument("--communication-frequency", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=25000, help="Per-rank mini-batch size for PINN training.")
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=None,
        help="Optional global mini-batch size; overrides batch-size via global-batch-size / world-size.",
    )
    parser.add_argument(
        "--batch-obs-size",
        type=int,
        default=None,
        help="Per-rank observation samples per batch (default: per-rank batch-size).",
    )
    parser.add_argument(
        "--batch-equ-size",
        type=int,
        default=None,
        help="Per-rank PDE collocation samples per batch (default: per-rank batch-size).",
    )
    parser.add_argument(
        "--batch-ghost-size",
        type=int,
        default=None,
        help="Per-rank ghost samples per neighbor per batch (default: per-rank batch-size).",
    )
    parser.add_argument(
        "--ensure-collocation-pool",
        action="store_true",
        help="Augment collocation pool so each rank has enough candidates for equ/ghost sampling.",
    )
    parser.add_argument(
        "--filter-cylinder-collocation",
        dest="filter_cylinder_collocation",
        action="store_true",
        default=True,
        help="Exclude collocation samples that fall inside the solid cylinder (default: enabled).",
    )
    parser.add_argument(
        "--no-filter-cylinder-collocation",
        dest="filter_cylinder_collocation",
        action="store_false",
        help="Disable cylinder-interior filtering for collocation samples.",
    )
    parser.add_argument(
        "--cylinder-center",
        type=float,
        nargs=2,
        metavar=("X0", "Y0"),
        default=list(CYLINDER_CENTER),
        help="Cylinder center (x0, y0) in normalized coordinates (default: 0 0).",
    )
    parser.add_argument(
        "--cylinder-radius",
        type=float,
        default=CYLINDER_RADIUS,
        help="Cylinder radius in normalized coordinates (default: 0.5).",
    )
    parser.add_argument("--data-workers", type=int, default=1, help="Number of DataLoader workers.")
    parser.add_argument("--disable-graphs", action="store_true")
    parser.add_argument(
        "--activation",
        choices=["sin", "tanh"],
        default="sin",
        help="Hidden-layer activation for the PINN backbone (default: sin).",
    )
    parser.add_argument(
        "--run-evaluation",
        dest="run_evaluation",
        action="store_true",
        default=True,
        help="Run global evaluation and aggregate metrics after training (default: enabled).",
    )
    parser.add_argument(
        "--skip-evaluation",
        dest="run_evaluation",
        action="store_false",
        help="Disable post-training evaluation.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--print-every", type=int, default=10, help="Print metrics every N epochs.")
    parser.add_argument(
        "--dist-backend",
        choices=["auto", "nccl", "gloo"],
        default="auto",
        help="torch.distributed backend when launched with torchrun",
    )
    world_size = max(1, get_world_size())
    PINNDataBuilderConfig.add_to_parser(
        parser,
        defaults={
            "num_obs_train_points": NUM_OBS_TRAIN_POINTS // world_size,
            "num_obs_eval_points": NUM_OBS_EVAL_POINTS,
            "num_equ_points": NUM_EQU_POINTS // world_size,
            "num_points_per_ghost_layer": 5000,
            "spatial_ghost_layer_thickness": 2.0,
            "time_ghost_layer_thickness": 2.0,
            "base_seed": 0,
        },
    )
    PINNParam.add_to_parser(
        parser,
        defaults={
            "learning_rate": 1e-3,
            "lr_warmup_fraction": 0.05,
            "lr_warmup_start_factor": 0.1,
            "lam_obs": 10.0,
            "lam_obs_scale": (1, 5, 100),
            "lam_equ": 10.0,
            "lam_ghost_u": 1.0,
            "lam_ghost_u_scale": (1, 5, 100),
            "lam_ghost_p_s": 1.0,
            "lam_ghost_p_t": 1.0,
            "lam_ghost_p_master_scale_s": 0.0,
            "lam_ghost_p_master_scale_t": 1.0,
            "lam_ghost_r": 0.0,
            "anchor_point": (-0.09*50, -0.09*50, 0.09*50),
            "anchor_p": 0.0,
            "lr_step_size": 5000,
            "lr_gamma": 0.3,
            "lr_patience": 200,
            "lr_t_max": None,
            "lr_min_factor": 0.01,
            "lr_eta_min": 0.0,
            "lr_scheduler": "steplr",
            "reynolds_number": 300.0,
        },
    )
    parser.add_argument(
        "--lr-scale",
        choices=["none", "sqrt", "linear"],
        default="none",
        help="Scale learning-rate by world-size (default: none).",
    )
    return parser.parse_args()


def build_model(
    rank: int,
    layer_dims: List[int],
    layout: DomainLayout,
    pinn_param: PINNParam,
    builder: PINNDataBuilder,
    args: argparse.Namespace,
) -> SubDomain_NSFNet:
    pinn_data = builder.build_data_for_rank(rank)
    return SubDomain_NSFNet(
        layer_dims=layer_dims,
        layout=layout,
        pinn_param=pinn_param,
        pinn_data=pinn_data,
        rank=rank,
        graphed=not args.disable_graphs,
        communication_frequency=args.communication_frequency,
        activation=args.activation,
        batch_size=args.batch_size,
        batch_obs_size=args.batch_obs_size,
        batch_equ_size=args.batch_equ_size,
        batch_ghost_size=args.batch_ghost_size,
        num_data_workers=args.data_workers,
        full_batch=args.full_batch,
    )


def main() -> None:
    args = parse_args()
    data_cfg = PINNDataBuilderConfig.from_args(args)
    start_time = time.perf_counter()

    device_type = args.device
    if device_type == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable.")
    if device_type not in {"cuda", "cpu"}:
        raise ValueError(f"Unsupported device type: {device_type}")

    backend = args.dist_backend
    if backend == "auto":
        backend = "nccl" if device_type == "cuda" else "gloo"
    init_distributed_if_needed(backend=backend)

    rank, world_size = get_world_info()
    if rank == 0:
        print(f"world_size={world_size}")
    if args.global_batch_size is not None:
        args.batch_size = resolve_per_rank_batch_size(args.global_batch_size, world_size)
        if rank == 0:
            print(f"global_batch_size={args.global_batch_size} -> batch_size(per-rank)={args.batch_size}")

    lr_scale_mode = str(args.lr_scale).lower()
    lr_factor = 1.0
    if lr_scale_mode == "sqrt":
        lr_factor = float(world_size) ** 0.5
    elif lr_scale_mode == "linear":
        lr_factor = float(world_size)
    elif lr_scale_mode != "none":
        raise ValueError(f"Unsupported lr_scale mode: {args.lr_scale}")
    if lr_factor != 1.0:
        args.learning_rate = float(args.learning_rate) * lr_factor
        if rank == 0:
            print(f"scaled learning_rate={args.learning_rate:.3e} (lr_scale={args.lr_scale}, factor={lr_factor:.3g})")
    args.output_dir = args.output_dir.resolve()
    if args.output_dir == DEFAULT_OUTPUT_DIR:
        args.output_dir = (DEFAULT_OUTPUT_DIR / f"{DEFAULT_RUN_NAME}_proc{world_size}").resolve()
    local_rank = get_local_rank()
    if device_type == "cuda":
        torch.cuda.set_device(local_rank)
        torch.set_float32_matmul_precision("high")

    dataset = load_dataset(
        args.data_dir,
        cache_path=args.data_cache,
        start_index=args.start_index,
        end_index=args.end_index,
        max_snapshots=args.max_snapshots,
        t0_index=args.t0_index,
        dt=args.dt,
        regenerate_cache=args.regenerate_cache,
    )

    domain = build_domain(dataset["spatial_bounds"], dataset["time_bounds"])
    layout = DomainLayout(domain, spatial_split_shape=args.spatial_splits, time_split_shape=args.time_splits)
    if layout.num_ranks != world_size:
        raise RuntimeError(
            f"World size {world_size} does not match domain layout (expected {layout.num_ranks}). "
            f"Launch via torchrun --nproc_per_node={layout.num_ranks}."
        )

    if rank == 0:
        print(layout)

    collocation_points = dataset["collocation_points"]
    cylinder_center = (float(args.cylinder_center[0]), float(args.cylinder_center[1]))
    cylinder_radius = float(args.cylinder_radius)
    if args.filter_cylinder_collocation:
        collocation_points = filter_collocation_points_outside_cylinder(
            collocation_points,
            center=cylinder_center,
            radius=cylinder_radius,
        )
    if args.ensure_collocation_pool:
        axis_count = domain.spatial_dim + domain.time_dim
        ghost_samples_per_rank = 4 * axis_count * data_cfg.num_points_per_ghost_layer
        per_rank_requirement = data_cfg.num_equ_points + ghost_samples_per_rank
        collocation_points = _ensure_per_rank_collocation_points(
            collocation_points,
            layout,
            per_rank_requirement,
            data_cfg.base_seed,
            cylinder_center=cylinder_center if args.filter_cylinder_collocation else None,
            cylinder_radius=cylinder_radius if args.filter_cylinder_collocation else None,
        )

    builder = data_cfg.build(
        domain_layout=layout,
        obs_data={"inputs": dataset["inputs"], "targets": dataset["targets"]},
        collocation_points=collocation_points,
    )

    layer_dims = build_layer_dims(domain, args.hidden_dim, args.hidden_layers)
    pinn_param = PINNParam.from_args(args)
    lam_ghost_p_s = pinn_param.lam_ghost_u if pinn_param.lam_ghost_p_s is None else float(pinn_param.lam_ghost_p_s)
    lam_ghost_p_t = pinn_param.lam_ghost_u if pinn_param.lam_ghost_p_t is None else float(pinn_param.lam_ghost_p_t)
    model = build_model(rank, layer_dims, layout, pinn_param, builder, args)

    accelerator = device_type
    trainer_devices: int | List[int] = [local_rank] if device_type == "cuda" else 1
    accumulate_grad_batches = int(model.full_batch_num_batches) if args.full_batch else 1
    gradient_clip_val: float | None = float(args.gradient_clip_val)
    if gradient_clip_val <= 0.0:
        gradient_clip_val = None
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accumulate_grad_batches=accumulate_grad_batches,
        accelerator=accelerator,
        devices=trainer_devices,
        gradient_clip_val=gradient_clip_val,
        gradient_clip_algorithm=args.gradient_clip_algorithm,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=rank == 0,
        logger=False,
        log_every_n_steps=1,
        callbacks=[CustomPrintCallback(print_every_n=args.print_every)],
    )

    trainer.fit(model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / f"cylinder3d-rank{rank}.ckpt"
    trainer.save_checkpoint(ckpt_path)
    save_rank_history(args.output_dir, "cylinder3d-history-rank", rank, model.get_training_history())

    distributed_barrier()
    if rank == 0:
        history = load_and_aggregate_histories(args.output_dir, "cylinder3d-history-rank", world_size)
        torch.save(history, args.output_dir / "cylinder3d-history.pt")

    evaluation_summary: dict[str, float] | None = None
    if rank == 0 and args.run_evaluation:
        ckpt_paths = [str(args.output_dir / f"cylinder3d-rank{i}.ckpt") for i in range(world_size)]
        global_model = Global_NSFNet(
            layout=layout,
            layer_dims=layer_dims,
            activation=args.activation,
            anchor_point=pinn_param.anchor_point,
            anchor_p=pinn_param.anchor_p,
        )
        global_model.load(ckpt_paths)
        predictions, _, _, _ = global_model.predict_full_domain(
            dataset["inputs"], compute_divergence=False, compute_vorticity=False
        )
        overall_err, component_errs = compute_velocity_rel_l2(
            predictions, dataset["targets"], layout.global_domain.spatial_dim
        )
        print(f"Relative L2 error on observations: {overall_err:.3e}")
        evaluation_summary = {"overall": overall_err}
        comp_labels = ["u", "v", "w"]
        for idx, err in enumerate(component_errs):
            label = comp_labels[idx] if idx < len(comp_labels) else f"comp{idx}"
            print(f"  {label}: {err:.3e}")
            evaluation_summary[label] = err

    if rank == 0:
        runtime_seconds = time.perf_counter() - start_time
        runtime_path = args.output_dir / "runtime.txt"
        lines = [
            f"world_size={world_size}",
            f"elapsed_seconds={runtime_seconds:.2f}",
            f"spatial_splits={list(args.spatial_splits)}",
            f"time_splits={args.time_splits}",
            f"full_batch={bool(args.full_batch)}",
            f"accumulate_grad_batches={accumulate_grad_batches}",
            f"gradient_clip_val={gradient_clip_val}",
            f"gradient_clip_algorithm={args.gradient_clip_algorithm}",
            f"lr_warmup_fraction={float(getattr(args, 'lr_warmup_fraction', 0.0) or 0.0)}",
            f"lr_warmup_start_factor={float(getattr(args, 'lr_warmup_start_factor', 0.0) or 0.0)}",
            f"lam_ghost_p_s={lam_ghost_p_s}",
            f"lam_ghost_p_t={lam_ghost_p_t}",
        ]
        if evaluation_summary:
            lines.append(f"overall_rel_l2={evaluation_summary.get('overall', float('nan')):.6e}")
            for key, value in evaluation_summary.items():
                if key == "overall":
                    continue
                lines.append(f"{key}_rel_l2={value:.6e}")
        runtime_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleanup_distributed()


if __name__ == "__main__":
    main()
