from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional


@dataclass
class PINNParam:
    lam_obs: float = 10.0
    lam_obs_scale: Optional[tuple[float, ...]] = None
    lam_equ: float = 1.0
    lam_ghost_u: float = 5.0
    lam_ghost_u_scale: Optional[tuple[float, ...]] = None
    lam_ghost_p_s: Optional[float] = None
    lam_ghost_p_t: Optional[float] = None
    lam_ghost_p_master_scale_s: float = 0.0
    lam_ghost_p_master_scale_t: float = 1.0
    lam_ghost_r: float = 1.0

    # Pressure gauge reference (optional)
    anchor_point: Optional[tuple[float, ...]] = None
    anchor_p: float = 0.0

    learning_rate: float = 1e-3
    reynolds_number: float = 100.0

    # Scheduler params
    lr_scheduler: Optional[str] = None
    lr_warmup_fraction: float = 0.0
    lr_warmup_start_factor: float = 0.0
    lr_step_size: int = 1000
    lr_gamma: float = 0.5
    lr_patience: int = 200
    lr_t_max: Optional[int] = None
    lr_min_factor: float = 0.0
    lr_eta_min: float = 0.0

    @classmethod
    def _resolved_default(cls, name: str, overrides: Optional[Mapping[str, Any]]) -> Any:
        if overrides and name in overrides:
            return overrides[name]
        return getattr(cls, name)

    @classmethod
    def add_to_parser(
        cls, parser: argparse.ArgumentParser, *, defaults: Optional[Mapping[str, Any]] = None
    ) -> argparse.ArgumentParser:
        """Attach PINNParam arguments to an argparse parser using class defaults as the single source of truth."""

        group = parser.add_argument_group("PINN parameters")
        group.add_argument("--learning-rate", type=float, default=cls._resolved_default("learning_rate", defaults))
        group.add_argument(
            "--lr-scheduler",
            choices=["steplr", "reducelronplateau", "cosine", "linear"],
            default=cls._resolved_default("lr_scheduler", defaults),
            help="Optional learning rate scheduler applied to the optimizer.",
        )
        group.add_argument(
            "--lr-warmup-fraction",
            type=float,
            default=cls._resolved_default("lr_warmup_fraction", defaults),
            help="Linearly warm up the learning rate over this fraction of total optimizer steps (default: disabled).",
        )
        group.add_argument(
            "--lr-warmup-start-factor",
            type=float,
            default=cls._resolved_default("lr_warmup_start_factor", defaults),
            help="Warmup start LR factor relative to learning-rate (default: 0.0).",
        )
        group.add_argument(
            "--lr-step-size",
            type=int,
            default=cls._resolved_default("lr_step_size", defaults),
            help="StepLR epoch interval before decay.",
        )
        group.add_argument(
            "--lr-gamma",
            type=float,
            default=cls._resolved_default("lr_gamma", defaults),
            help="Multiplicative factor for StepLR and ReduceLROnPlateau.",
        )
        group.add_argument(
            "--lr-patience",
            type=int,
            default=cls._resolved_default("lr_patience", defaults),
            help="Patience for ReduceLROnPlateau.",
        )
        group.add_argument(
            "--lr-t-max",
            type=int,
            default=cls._resolved_default("lr_t_max", defaults),
            help="Number of epochs for cosine or linear schedules; defaults to max_epochs if unset.",
        )
        group.add_argument(
            "--lr-min-factor",
            type=float,
            default=cls._resolved_default("lr_min_factor", defaults),
            help="Final LR factor for the linear scheduler (0.0 reaches zero, 0.1 keeps 10%%).",
        )
        group.add_argument(
            "--lr-eta-min",
            type=float,
            default=cls._resolved_default("lr_eta_min", defaults),
            help="Minimum LR for cosine annealing.",
        )
        group.add_argument("--lam-obs", type=float, default=cls._resolved_default("lam_obs", defaults))
        group.add_argument(
            "--lam-obs-scale",
            type=float,
            nargs="+",
            default=cls._resolved_default("lam_obs_scale", defaults),
            help="Optional per-velocity-component scaling applied inside observation MSE (provide spatial_dim values).",
        )
        group.add_argument("--lam-equ", type=float, default=cls._resolved_default("lam_equ", defaults))
        group.add_argument("--lam-ghost-u", type=float, default=cls._resolved_default("lam_ghost_u", defaults))
        group.add_argument(
            "--lam-ghost-u-scale",
            type=float,
            nargs="+",
            default=cls._resolved_default("lam_ghost_u_scale", defaults),
            help="Optional per-velocity-component scaling applied inside ghost u-continuity MSE (provide spatial_dim values).",
        )
        group.add_argument(
            "--lam-ghost-p-s",
            type=float,
            default=cls._resolved_default("lam_ghost_p_s", defaults),
            help="Ghost-layer continuity weight for pressure across spatial interfaces (default: falls back to lam-ghost-u).",
        )
        group.add_argument(
            "--lam-ghost-p-t",
            type=float,
            default=cls._resolved_default("lam_ghost_p_t", defaults),
            help="Ghost-layer continuity weight for pressure across time interfaces (default: falls back to lam-ghost-u).",
        )
        group.add_argument(
            "--lam-ghost-p-master-scale-s",
            type=float,
            default=cls._resolved_default("lam_ghost_p_master_scale_s", defaults),
            help="Scale lam-ghost-p-s on anchor-point (master) ranks (default: 0.0).",
        )
        group.add_argument(
            "--lam-ghost-p-master-scale-t",
            type=float,
            default=cls._resolved_default("lam_ghost_p_master_scale_t", defaults),
            help="Scale lam-ghost-p-t on anchor-point (master) ranks (default: 1.0).",
        )
        group.add_argument("--lam-ghost-r", type=float, default=cls._resolved_default("lam_ghost_r", defaults))
        group.add_argument(
            "--anchor-point",
            type=float,
            nargs="+",
            default=cls._resolved_default("anchor_point", defaults),
            help=(
                "Anchor spatial coordinates, e.g. '--anchor-point -5 1e-6' for 2D "
                "or '--anchor-point -5 1e-6 0' for 3D (default: unset)."
            ),
        )
        group.add_argument(
            "--anchor-p",
            type=float,
            default=cls._resolved_default("anchor_p", defaults),
            help="Anchor pressure target value (default: 0).",
        )
        group.add_argument("--reynolds-number", type=float, default=cls._resolved_default("reynolds_number", defaults))
        return parser

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PINNParam":
        """Construct a PINNParam from argparse args, ignoring unrelated fields."""

        field_names = {f.name for f in fields(cls)}
        values = {name: getattr(args, name) for name in field_names if hasattr(args, name)}

        anchor_point = getattr(args, "anchor_point", None)
        if anchor_point is not None:
            values["anchor_point"] = tuple(float(v) for v in anchor_point)

        lam_obs_scale = getattr(args, "lam_obs_scale", None)
        if lam_obs_scale is not None:
            values["lam_obs_scale"] = tuple(float(v) for v in lam_obs_scale)

        lam_ghost_u_scale = getattr(args, "lam_ghost_u_scale", None)
        if lam_ghost_u_scale is not None:
            values["lam_ghost_u_scale"] = tuple(float(v) for v in lam_ghost_u_scale)

        return cls(**values)
