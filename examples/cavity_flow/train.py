from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import List

import numpy as np
import pytorch_lightning as pl
import torch
import scipy.io

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from distpinns.data import PINNDataBuilder, PINNDataBuilderConfig
from distpinns.domain import DomainLayout
from distpinns.models import Global_NSFNet, PINNParam, SubDomain_NSFNet
from distpinns.utils import CustomPrintCallback, save_prediction_to_mat
from examples.cavity_flow.utils import (
    DATA_FILENAME,
    build_domain as build_cavity_domain,
    build_layer_dims,
    compute_velocity_rel_l2,
    load_dataset,
    subsample_uniform_grid,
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

NUM_EQU_POINTS = 5000
NUM_DATA_POINTS = 100
DEFAULT_OUTPUT_DIR = (Path(__file__).resolve().parent / "runs").resolve()
DEFAULT_RUN_NAME = "cavity"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed PINN example on the cavity flow dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--obs-grid",
        type=int,
        nargs=2,
        metavar=("NX", "NY"),
        default=(10, 10),
        help="Uniform subsampling grid for observation data (default: 10 10). Use 257 257 to keep the full grid.",
    )
    parser.add_argument("--max-epochs", type=int, default=12000)
    parser.add_argument(
        "--gradient-clip-val",
        type=float,
        default=1.0,
        help="Gradient clipping value (default: disabled; set >0 to enable).",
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
    parser.add_argument("--spatial-splits", type=int, nargs=2, default=[1, 1], help="Subdomain splits along x and y.")
    parser.add_argument("--hidden-dim", type=int, default=80)
    parser.add_argument("--hidden-layers", type=int, default=6)
    parser.add_argument("--communication-frequency", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1250, help="Per-rank mini-batch size for PINN training.")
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
    parser.add_argument("--data-workers", type=int, default=1, help="Number of worker processes for the PINN dataloader.")
    parser.add_argument("--disable-graphs", action="store_true")
    parser.add_argument(
        "--run-evaluation",
        dest="run_evaluation",
        action="store_true",
        default=True,
        help="Run global evaluation and save results after training (default: enabled).",
    )
    parser.add_argument(
        "--skip-evaluation",
        dest="run_evaluation",
        action="store_false",
        help="Disable post-training evaluation.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--print-every", type=int, default=100, help="Print metrics every N epochs.")
    parser.add_argument(
        "--dist-backend",
        choices=["auto", "nccl", "gloo"],
        default="auto",
        help="torch.distributed backend when launched with torchrun",
    )
    PINNDataBuilderConfig.add_to_parser(
        parser,
        defaults={
            "num_obs_train_points": NUM_DATA_POINTS // get_world_size(),
            "num_obs_eval_points": 0,
            "num_equ_points": NUM_EQU_POINTS // get_world_size(),
            "num_points_per_ghost_layer": 100,
            "spatial_ghost_layer_thickness": 0.2,
            "time_ghost_layer_thickness": None,
            "base_seed": 0,
        },
    )
    PINNParam.add_to_parser(
        parser,
        defaults={
            "learning_rate": 1e-2,
            "lam_obs": 10.0,
            "lam_equ": 4.0,
            "lam_ghost_u": 1.0,
            "lam_ghost_p_s": 1.0,
            "lam_ghost_p_t": 1.0,  # optional
            "lam_ghost_p_master_scale_s": 0.0,
            "lam_ghost_p_master_scale_t": 0.0, # optional
            "lam_ghost_r": 0.0,
            "anchor_point": (0.25, 0.25),
            "anchor_p": 0.0,
            "lr_step_size": 1500,
            "lr_gamma": 0.5,
            "lr_patience": 200,
            "lr_t_max": None,
            "lr_min_factor": 0.0,
            "lr_eta_min": 0.0,
            "lr_scheduler": "steplr",
            "reynolds_number": 100.0,
        },
    )
    parser.add_argument(
        "--lr-scale",
        choices=["none", "sqrt", "linear"],
        default="none",
        help="Scale learning-rate by world-size (default: none; recommended for full-batch strong scaling).",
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
    model = SubDomain_NSFNet(
        layer_dims=layer_dims,
        layout=layout,
        pinn_param=pinn_param,
        pinn_data=pinn_data,
        rank=rank,
        graphed=not args.disable_graphs,
        communication_frequency=args.communication_frequency,
        batch_size=args.batch_size,
        batch_obs_size=args.batch_obs_size,
        batch_equ_size=args.batch_equ_size,
        batch_ghost_size=args.batch_ghost_size,
        num_data_workers=args.data_workers,
        full_batch=args.full_batch,
    )
    return model


def main() -> None:
    args = parse_args()
    data_cfg = PINNDataBuilderConfig.from_args(args)
    start_time = time.perf_counter()

    device_type = args.device
    if device_type == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    if device_type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but no GPU is available.")
    if device_type not in {"cuda", "cpu"}:
        raise ValueError(f"Unsupported device type: {device_type}")

    backend = args.dist_backend
    if backend == "auto":
        backend = "nccl" if device_type == "cuda" else "gloo"
    init_distributed_if_needed(backend=backend)
    print(f"backend: {backend}")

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

    domain = build_cavity_domain()
    layout = DomainLayout(domain, spatial_split_shape=args.spatial_splits)
    if layout.num_ranks != world_size:
        raise RuntimeError(
            f"World size {world_size} does not match domain splits {args.spatial_splits} "
            f"(expected {layout.num_ranks}). Run with torchrun --nproc_per_node={layout.num_ranks}."
        )

    obs_data = load_dataset(args.data_dir)
    train_obs = obs_data
    if args.obs_grid is not None:
        nx, ny = int(args.obs_grid[0]), int(args.obs_grid[1])
        train_obs = subsample_uniform_grid(
            obs_data["inputs"],
            obs_data["targets"],
            tuple(int(v) for v in obs_data["grid_shape"]),
            nx=nx,
            ny=ny,
        )
        if rank == 0:
            print(f"Using uniform obs grid for training: nx={nx}, ny={ny} (points={train_obs['inputs'].shape[0]}).")

    builder = data_cfg.build(
        domain_layout=layout,
        obs_data={"inputs": train_obs["inputs"], "targets": train_obs["targets"]},
    )

    layer_dims = build_layer_dims(domain, args.hidden_dim, args.hidden_layers)

    pinn_param = PINNParam.from_args(args)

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
    ckpt_path = args.output_dir / f"cavity-rank{rank}.ckpt"
    trainer.save_checkpoint(ckpt_path)
    save_rank_history(args.output_dir, "cavity-history-rank", rank, model.get_training_history())

    distributed_barrier()

    evaluation_summary: dict[str, float] | None = None
    if rank == 0 and args.run_evaluation:
        ckpt_paths = [str(args.output_dir / f"cavity-rank{i}.ckpt") for i in range(world_size)]
        history = load_and_aggregate_histories(args.output_dir, "cavity-history-rank", world_size)
        global_model = Global_NSFNet(
            layout=layout,
            layer_dims=layer_dims,
            anchor_point=pinn_param.anchor_point,
            anchor_p=pinn_param.anchor_p,
        )
        global_model.load(ckpt_paths)
        predictions, div_pred, _, _ = global_model.predict_full_domain(obs_data["inputs"], compute_divergence=True)
        overall_err, component_errs = compute_velocity_rel_l2(predictions, obs_data["targets"], layout.global_domain.spatial_dim)
        print(f"Relative L2 error on observations: {overall_err:.3e}")
        evaluation_summary = {"overall": overall_err}
        comp_labels = ["u", "v", "w"]
        for idx, err in enumerate(component_errs):
            label = comp_labels[idx] if idx < len(comp_labels) else f"comp{idx}"
            print(f"  {label}: {err:.3e}")
            evaluation_summary[label] = err

        # Pressure evaluation (zero-mean gauge) against reference mat file.
        ref_path = args.data_dir / DATA_FILENAME
        if ref_path.exists():
            ref_payload = scipy.io.loadmat(ref_path)
            if "P_ref" in ref_payload:
                p_ref = np.asarray(ref_payload["P_ref"], dtype=np.float64)
                p_pred = predictions[:, 2].detach().cpu().numpy().reshape(p_ref.shape)
                mask = np.isfinite(p_ref)
                if np.any(mask):
                    p_ref0 = p_ref[mask] - float(np.mean(p_ref[mask]))
                    p_pred0 = p_pred[mask] - float(np.mean(p_pred[mask]))
                    denom = np.linalg.norm(p_ref0.ravel()) + 1e-12
                    p_err = float(np.linalg.norm((p_pred0 - p_ref0).ravel()) / denom)
                    print(f"  p: {p_err:.3e}")
                    evaluation_summary["p"] = p_err

        lam_ghost_p_s = pinn_param.lam_ghost_u if pinn_param.lam_ghost_p_s is None else float(pinn_param.lam_ghost_p_s)
        lam_ghost_p_t = pinn_param.lam_ghost_u if pinn_param.lam_ghost_p_t is None else float(pinn_param.lam_ghost_p_t)
        lam_params = {
            "lam_obs": pinn_param.lam_obs,
            "lam_equ": pinn_param.lam_equ,
            "lam_ghost_u": pinn_param.lam_ghost_u,
            "lam_ghost_p_s": lam_ghost_p_s,
            "lam_ghost_p_t": lam_ghost_p_t,
            "lam_ghost_p_master_scale_s": pinn_param.lam_ghost_p_master_scale_s,
            "lam_ghost_p_master_scale_t": pinn_param.lam_ghost_p_master_scale_t,
            "lam_ghost_r": pinn_param.lam_ghost_r,
        }
        save_prediction_to_mat(
            args.output_dir / "cavity_result.mat",
            predictions,
            obs_data["grid_shape"],
            div_pred=div_pred,
            loss_history=history,
            lambda_params=lam_params,
        )

    if rank == 0:
        runtime_seconds = time.perf_counter() - start_time
        runtime_path = args.output_dir / "runtime.txt"
        lines = [
            f"world_size={world_size}",
            f"elapsed_seconds={runtime_seconds:.2f}",
            f"full_batch={bool(args.full_batch)}",
            f"accumulate_grad_batches={accumulate_grad_batches}",
            f"gradient_clip_val={gradient_clip_val}",
            f"gradient_clip_algorithm={args.gradient_clip_algorithm}",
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
