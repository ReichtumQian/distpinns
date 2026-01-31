from __future__ import annotations

from typing import Any, Callable

import torch


def make_graphed_callables(func: Callable[..., Any], *sample_args: Any) -> Callable[..., Any]:
    """Attempt to wrap ``func`` using ``torch.cuda.make_graphed_callables``.

    If graph capture fails for any reason, log the error and return ``func`` itself.
    """

    try:
        return torch.cuda.make_graphed_callables(func, sample_args)
    except Exception as err:  # pragma: no cover - best-effort logging
        name = getattr(func, "__name__", repr(func))
        print(
            f"[CUDA Graph] Failed to create for {name}: {err}. "
            "Falling back to eager PyTorch implementation."
        )
        return func


__all__ = ["make_graphed_callables"]
