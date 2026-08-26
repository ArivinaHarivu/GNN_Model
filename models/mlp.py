"""
mlp.py

Shared MLP building block used throughout the MeshGraphNet architecture.

Every hidden layer applies: Linear -> LayerNorm -> ReLU.
The final layer is Linear only (no activation, no norm) unless
``activate_final=True``.

This design follows the MeshGraphNet paper: LayerNorm (not BatchNorm) is
used because node counts vary per graph — BatchNorm's per-batch statistics
are unreliable with variable-size inputs.
"""

import torch
import torch.nn as nn
from typing import List


class MLP(nn.Module):
    """
    Multi-layer perceptron with LayerNorm + ReLU on hidden layers.

    Parameters
    ----------
    in_dim : int
        Input feature dimension.
    out_dim : int
        Output feature dimension.
    hidden_dim : int, optional
        Width of each hidden layer. Default 128.
    num_layers : int, optional
        Total number of linear layers (including the output layer).
        Must be >= 1. With ``num_layers=1`` the network is a single
        linear map (no hidden layers, no activation). Default 2.
    activate_final : bool, optional
        If True, apply LayerNorm + ReLU to the output layer as well.
        Default False (standard: output layer has no activation).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        activate_final: bool = False,
    ) -> None:
        super().__init__()

        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")

        layers: List[nn.Module] = []
        current_dim = in_dim

        # Hidden layers (all layers except the last)
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim

        # Final (output) layer — no norm/activation by default
        layers.append(nn.Linear(current_dim, out_dim))
        if activate_final:
            layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.ReLU())

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(..., in_dim)``.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(..., out_dim)``.
        """
        if x.dim() == 2 and x.size(0) > 100000:
            chunks = [self.net(chunk) for chunk in torch.split(x, 100000, dim=0)]
            return torch.cat(chunks, dim=0)
        return self.net(x)
