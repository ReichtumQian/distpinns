from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn


class SineActivation(nn.Module):
    """Element-wise sine activation used by NSFnets/SIREN models."""

    def forward(self, inputs):
        return torch.sin(inputs)


def _resolve_activation(spec: Optional[Union[str, nn.Module]]) -> nn.Module:
    if spec is None:
        return nn.Tanh()
    if isinstance(spec, nn.Module):
        return spec
    name = str(spec).lower()
    if name in {"sin", "sine"}:
        return SineActivation()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {spec}")


class FeedForwardNet(nn.Module):
    """Simple fully connected network with shared activation."""

    def __init__(self, layer_dims: Sequence[int], activation: Optional[Union[str, nn.Module]] = None) -> None:
        super().__init__()
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must include at least input and output dimensions.")
        self.layer_dims = [int(dim) for dim in layer_dims]
        self.activation = _resolve_activation(activation)
        self.layers = nn.ModuleList(
            nn.Linear(self.layer_dims[i], self.layer_dims[i + 1]) for i in range(len(self.layer_dims) - 1)
        )

    def forward(self, inputs):
        x = inputs
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)
