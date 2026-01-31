"""Top-level package for the distributed PINNs library.

This module exposes the most commonly used subpackages (``distpinns.data``,
``distpinns.domain`` …) along with their primary classes so that downstream
code can simply import from :mod:`distpinns` without worrying about the
internal layout.
"""

from __future__ import annotations

from importlib import import_module

from . import data, domain, models, utils
from .data import ObservationData, PINNData, PINNDataBuilder, PINNDataBuilderConfig, PINNDataset
from .domain import Domain, DomainLayout
from .model import FeedForwardNet, Global_NSFNet, PINNParam, SubDomain_NSFNet  # legacy compatibility
from .models import BaseNSFPINN
from .utils import CustomPrintCallback, save_prediction_to_mat

__all__ = [
    "data",
    "domain",
    "models",
    "utils",
    "ObservationData",
    "PINNData",
    "PINNDataBuilder",
    "PINNDataBuilderConfig",
    "PINNDataset",
    "Domain",
    "DomainLayout",
    "FeedForwardNet",
    "Global_NSFNet",
    "PINNParam",
    "SubDomain_NSFNet",
    "BaseNSFPINN",
    "CustomPrintCallback",
    "save_prediction_to_mat",
]


def __getattr__(name: str):
    """Lazy-load optional namespaces (e.g., distpinns.data.builders)."""
    if name in {"data", "domain", "models", "utils"}:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
