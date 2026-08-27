"""
encoder.py

Encoders for the MeshGraphNet input features.

Each encoder is a two-layer MLP that projects raw input features into
the shared hidden embedding space (``hidden_dim = 128``). Following the
original MeshGraphNet paper, separate encoders are used for nodes, edges,
and the graph-level global attribute.

Input dimensions are set via config and must match the feature vectors
produced by ``graph_builder/feature_extraction.py``:
    - Node:   [x, y, z, is_interior, is_boundary, is_load,
               hops_to_nearest_fixed, hops_to_nearest_loaded]  → (N, 8)
    - Edge:   [dx, dy, dz, length]                             → (E, 4)
    - Global: [total_load_magnitude]                           → (1, 1)
"""

import torch
import torch.nn as nn

from models.mlp import MLP


class NodeEncoder(nn.Module):
    """
    Projects raw node features into the hidden embedding space.

    Parameters
    ----------
    node_in_dim : int
        Number of raw node features (default 8 after hop-feature addition).
    hidden_dim : int
        Output embedding dimension (shared across all model components).
    """

    def __init__(self, node_in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = MLP(node_in_dim, hidden_dim, hidden_dim=hidden_dim, num_layers=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Raw node features, shape ``(N, node_in_dim)``.

        Returns
        -------
        torch.Tensor
            Node embeddings, shape ``(N, hidden_dim)``.
        """
        return self.mlp(x)


class EdgeEncoder(nn.Module):
    """
    Projects raw edge features into the hidden embedding space.

    Parameters
    ----------
    edge_in_dim : int
        Number of raw edge features (default 4: dx, dy, dz, length).
    hidden_dim : int
        Output embedding dimension.
    """

    def __init__(self, edge_in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = MLP(edge_in_dim, hidden_dim, hidden_dim=hidden_dim, num_layers=2)

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        edge_attr : torch.Tensor
            Raw edge features, shape ``(E, edge_in_dim)``.

        Returns
        -------
        torch.Tensor
            Edge embeddings, shape ``(E, hidden_dim)``.
        """
        return self.mlp(edge_attr)


class GlobalEncoder(nn.Module):
    """
    Projects the graph-level global attribute into the hidden embedding space.

    The global vector is broadcast to every node at each processor layer
    (see processor.py), giving all nodes direct access to global context
    such as the applied load magnitude — regardless of their graph distance
    from the load or boundary condition nodes.

    Parameters
    ----------
    global_in_dim : int
        Number of raw global features (default 1: total_load_magnitude).
    hidden_dim : int
        Output embedding dimension.
    """

    def __init__(self, global_in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.mlp = MLP(global_in_dim, hidden_dim, hidden_dim=hidden_dim, num_layers=2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        u : torch.Tensor
            Raw global features, shape ``(B_graphs, global_in_dim)``.

        Returns
        -------
        torch.Tensor
            Global embedding, shape ``(B_graphs, hidden_dim)``.
        """
        return self.mlp(u)
