"""
decoder.py

Displacement decoder for MeshGraphNet.

Takes the final node embeddings from the 15-layer processor and maps
them to per-node displacement predictions (ux, uy, uz).

This is the only network output that has trainable parameters directly
supervised by L_u. All other quantities (strain, stress, VM, SF) are
derived from this prediction through the physics pipeline.
"""

import torch
import torch.nn as nn

from models.mlp import MLP


class DisplacementDecoder(nn.Module):
    """
    MLP head that maps node embeddings to displacement vectors.

    Parameters
    ----------
    hidden_dim : int
        Input embedding dimension (output of the processor).
    out_dim : int
        Output dimension. Default 3 for (ux, uy, uz).
        Set to 2 for 2-D planar problems.
    """

    def __init__(self, hidden_dim: int = 128, out_dim: int = 3) -> None:
        super().__init__()
        # Two hidden layers then a linear output (no activation — displacements
        # can be positive or negative with no bounded range).
        self.mlp = MLP(hidden_dim, out_dim, hidden_dim=hidden_dim, num_layers=2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : torch.Tensor
            Node embeddings from the processor, shape ``(N, hidden_dim)``.

        Returns
        -------
        torch.Tensor
            Predicted displacements, shape ``(N, out_dim)``.
            Columns: ``[ux, uy, uz]``.
        """
        return self.mlp(h)
