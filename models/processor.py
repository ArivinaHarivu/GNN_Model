"""
processor.py

MPNN message-passing blocks and the processor stack for MeshGraphNet.

``MPNNBlock`` implements one round of the Graph Network update (Battaglia
et al., 2018):
    1. Edge update  — e' = f_e(e, h_src, h_dst, [u_broadcast])
    2. Node update  — h' = f_v(h, agg(e'), [u_broadcast])
    3. Global update — u' = f_u(u, mean(h'), mean(e'))  [if use_global]
    4. Residual connections on all three states.

The ``use_global`` flag is the key reuse mechanism (DRY/SRP): both the
main 15-layer processor (use_global=True) and stress_net's local 2–3-layer
MP (use_global=False) use the same class, differing only in this flag.

Global broadcast (use_global=True) serves as the long-range information
pathway: every node reads the global state at every layer, so any two
nodes are connected via node→global→node in effectively two hops,
independent of their actual graph distance.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool

from models.mlp import MLP


class MPNNBlock(nn.Module):
    """
    One message-passing round with optional global state update.

    Parameters
    ----------
    hidden_dim : int
        Embedding dimension for nodes, edges, and (if used) global state.
    use_global : bool
        If True, the global state vector is broadcast into edge and node
        updates and is itself updated via aggregated node/edge means.
        If False, the block is a plain MPNN with no global state.
    """

    def __init__(self, hidden_dim: int, use_global: bool = True) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_global = use_global

        # Edge MLP: [e, h_src, h_dst, (u_broadcast if global)] -> e'
        edge_in = 3 * hidden_dim + (hidden_dim if use_global else 0)
        self.edge_mlp = MLP(edge_in, hidden_dim, hidden_dim=hidden_dim, num_layers=2)

        # Node MLP: [h, agg(e'), (u_broadcast if global)] -> h'
        node_in = 2 * hidden_dim + (hidden_dim if use_global else 0)
        self.node_mlp = MLP(node_in, hidden_dim, hidden_dim=hidden_dim, num_layers=2)

        # Global MLP: [u, mean(h'), mean(e')] -> u'  (only if use_global)
        if use_global:
            self.global_mlp = MLP(
                3 * hidden_dim, hidden_dim, hidden_dim=hidden_dim, num_layers=2
            )

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        edge_index: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Parameters
        ----------
        h : torch.Tensor
            Node embeddings, shape ``(N, hidden_dim)``.
        e : torch.Tensor
            Edge embeddings, shape ``(E, hidden_dim)``.
        edge_index : torch.Tensor
            Directed edge index, shape ``(2, E)``.
        u : torch.Tensor, optional
            Global state, shape ``(B_graphs, hidden_dim)``.
            Required when ``use_global=True``.
        batch : torch.Tensor, optional
            Node-to-graph mapping, shape ``(N,)``.
            Required when ``use_global=True``.

        Returns
        -------
        h_out : torch.Tensor
            Updated node embeddings, shape ``(N, hidden_dim)``.
        e_out : torch.Tensor
            Updated edge embeddings, shape ``(E, hidden_dim)``.
        u_out : torch.Tensor or None
            Updated global state, shape ``(B_graphs, hidden_dim)``,
            or None if ``use_global=False``.
        """
        if self.use_global:
            assert u is not None, "u required when use_global=True"
            assert batch is not None, "batch required when use_global=True"

        src, dst = edge_index[0], edge_index[1]
        N = h.size(0)

        # ------------------------------------------------------------------
        # 1. Edge update
        # ------------------------------------------------------------------
        edge_inputs = [e, h[src], h[dst]]
        if self.use_global:
            # Broadcast global state to each edge via the source node's graph
            u_e = u[batch[src]]  # (E, hidden_dim)
            edge_inputs.append(u_e)

        e_new = self.edge_mlp(torch.cat(edge_inputs, dim=-1))
        e_out = e + e_new  # residual

        # ------------------------------------------------------------------
        # 2. Node update — aggregate incoming edge messages
        # ------------------------------------------------------------------
        # Sum messages from incoming edges to each destination node
        agg = torch.zeros(N, self.hidden_dim, device=h.device, dtype=h.dtype)
        agg.scatter_add_(
            0,
            dst.unsqueeze(-1).expand(-1, self.hidden_dim),
            e_out,
        )

        node_inputs = [h, agg]
        if self.use_global:
            u_n = u[batch]  # (N, hidden_dim)
            node_inputs.append(u_n)

        h_new = self.node_mlp(torch.cat(node_inputs, dim=-1))
        h_out = h + h_new  # residual

        # ------------------------------------------------------------------
        # 3. Global update (only when use_global=True)
        # ------------------------------------------------------------------
        if self.use_global:
            # Per-graph mean of updated nodes and edges
            h_mean = global_mean_pool(h_out, batch)         # (B_graphs, hidden_dim)
            e_batch = batch[src]                             # graph index per edge
            e_mean = global_mean_pool(e_out, e_batch)       # (B_graphs, hidden_dim)

            global_inputs = torch.cat([u, h_mean, e_mean], dim=-1)
            u_new = self.global_mlp(global_inputs)
            u_out: Optional[torch.Tensor] = u + u_new       # residual
        else:
            u_out = None

        return h_out, e_out, u_out


class ProcessorStack(nn.Module):
    """
    Stack of ``MPNNBlock`` layers forming the GNN processor.

    Parameters
    ----------
    hidden_dim : int
        Embedding dimension, shared by all blocks.
    num_layers : int
        Number of message-passing rounds.
    use_global : bool
        Passed to every ``MPNNBlock``. True for the main 15-layer
        processor; False for stress_net's local MP.
    use_checkpointing : bool
        If True, applies torch.utils.checkpoint to each MPNN block during
        training to reduce activation memory by ~85-90%.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        use_global: bool = True,
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.blocks = nn.ModuleList(
            [MPNNBlock(hidden_dim, use_global=use_global) for _ in range(num_layers)]
        )

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        edge_index: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Run all message-passing blocks sequentially with optional checkpointing.
        """
        import torch.utils.checkpoint as checkpoint

        for block in self.blocks:
            if self.use_checkpointing and self.training and h.requires_grad:
                def custom_forward(h_, e_, u_):
                    return block(h_, e_, edge_index, u_, batch)

                h, e, u = checkpoint.checkpoint(
                    custom_forward, h, e, u, use_reentrant=False
                )
            else:
                h, e, u = block(h, e, edge_index, u, batch)
        return h, e, u
