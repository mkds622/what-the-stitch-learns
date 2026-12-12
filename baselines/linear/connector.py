"""A linear map from A's activation at the cut to B's.

It sits where the coder of cases 3 and 4 sits and works in the same units: A's
activation is multiplied by ``scale_in`` before the map and the map's output
divided by ``scale_out`` before B. One map is applied to every token.
"""

from __future__ import annotations

import torch
from torch import nn


class LinearConnector(nn.Module):
    """``scale_in``, a linear layer, then ``1 / scale_out``, per token.

    Args:
        d_in: width of A's activation.
        d_out: width of B's activation.
        scale_in: the scalar A's activation is multiplied by.
        scale_out: the scalar B's activation is multiplied by; the map's output
            is divided by it.
    """

    def __init__(self, d_in: int, d_out: int, scale_in: float, scale_out: float):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        self.scale_in = float(scale_in)
        self.scale_out = float(scale_out)

    def forward(self, activation: torch.Tensor) -> torch.Tensor:
        shape = activation.shape
        mapped = self.linear(activation.reshape(-1, shape[-1]) * self.scale_in)
        return (mapped / self.scale_out).reshape(*shape[:-1], -1)

    def as_coder(self) -> nn.Module:
        """The map in the form ``stitch.evaluate.substitution_accuracy`` reads.

        That function scales the activation, calls what it is given, takes the
        first of the two values returned and undoes the output scale itself.
        """
        return _InScaledUnits(self.linear)


class _InScaledUnits(nn.Module):
    """The linear layer alone, returning ``(output, empty latents)`` like a coder."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.linear(x), x.new_zeros(x.shape[0], 0)