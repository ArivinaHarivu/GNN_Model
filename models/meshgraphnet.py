"""
meshgraphnet.py

Top-level MeshGraphNet nn.Module that assembles all components into a
single forward pass.

Forward pass overview
---------------------

    graph (x, edge_attr, u, edge_index, pos, elem_conn)
                │
         ┌──────┴──────┐
    NodeEncoder   EdgeEncoder  GlobalEncoder
         │              │            │
         └──────┬────────────────────┘
                │
        ProcessorStack × 15  (use_global=True, global broadcast)
                │
         ┌──────┴──────┐
         │             │
    DisplacementDecoder   (h, e passed to StressNet)
         │
      u_pred (N, 3)
         │
  PhysicsBridge (detaches u_pred)
         │
      eps_physics (N, 6)  ← no gradient
         │
      StressNet(eps_physics, h_node, e_edge)
         │
      sigma_pred (N, 6)
         │
  PhysicsBridge (grad flows back through sigma)
         │
      vm (N,),  sf (N,)

Gradient isolation
------------------
ADR-005 Decision #5: L_sigma / L_eps_corr / L_VM do NOT backpropagate
into u_pred. The displacement decoder is supervised by L_u only.
This is enforced by PhysicsBridge detaching u_pred before the B-matrix
computation.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from graph_builder.mesh_data import MeshData
from models.decoder import DisplacementDecoder
from models.encoder import EdgeEncoder, GlobalEncoder, NodeEncoder
from models.physics_bridge import PhysicsBridge
from models.processor import ProcessorStack
from models.stress_net import StressNet


class MeshGraphNet(nn.Module):
    """
    Physics-informed GNN surrogate for structural FEM.

    Parameters
    ----------
    node_in_dim : int
        Dimension of raw node features. Default 11 (from training
        pipeline dataloader: x, y, z, is_fixed, is_loaded, is_surface,
        hops_to_fixed, hops_to_load, Fx, Fy, Fz).
    edge_in_dim : int
        Dimension of raw edge features. Default 4 (dx, dy, dz, length).
    global_in_dim : int
        Dimension of the graph-level global feature. Default 1
        (total_load_magnitude).
    hidden_dim : int
        Shared embedding dimension for nodes, edges, and global state.
        Default 128.
    num_processor_layers : int
        Number of message-passing rounds in the main processor. Default 15.
    stress_net_local_mp_layers : int
        Number of local MP rounds in StressNet. Default 3.
    E : float
        Young's modulus (Pa). Default 210e9.
    nu : float
        Poisson's ratio. Default 0.3.
    yield_strength : float
        Yield strength (Pa). Default 420e6.
    """

    def __init__(
        self,
        node_in_dim: int = 11,
        edge_in_dim: int = 4,
        global_in_dim: int = 1,
        hidden_dim: int = 128,
        num_processor_layers: int = 15,
        stress_net_local_mp_layers: int = 3,
        E: float = 210.0e9,
        nu: float = 0.3,
        yield_strength: float = 420.0e6,
    ) -> None:
        super().__init__()

        # ------------------------------------------------------------------
        # Encoders
        # ------------------------------------------------------------------
        self.node_encoder = NodeEncoder(node_in_dim, hidden_dim)
        self.edge_encoder = EdgeEncoder(edge_in_dim, hidden_dim)
        self.global_encoder = GlobalEncoder(global_in_dim, hidden_dim)

        # ------------------------------------------------------------------
        # Processor (15 layers, global broadcast)
        # ------------------------------------------------------------------
        self.processor = ProcessorStack(
            hidden_dim=hidden_dim,
            num_layers=num_processor_layers,
            use_global=True,
        )

        # ------------------------------------------------------------------
        # Displacement decoder
        # ------------------------------------------------------------------
        self.displacement_decoder = DisplacementDecoder(hidden_dim, out_dim=3)

        # ------------------------------------------------------------------
        # Physics bridge (zero parameters)
        # ------------------------------------------------------------------
        self.physics_bridge = PhysicsBridge(E, nu, yield_strength)

        # ------------------------------------------------------------------
        # Stress network (geometry-aware)
        # ------------------------------------------------------------------
        self.stress_net = StressNet(
            hidden_dim=hidden_dim,
            local_mp_layers=stress_net_local_mp_layers,
        )

    def forward(self, data: MeshData) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.

        Parameters
        ----------
        data : MeshData
            A (possibly batched) PyG MeshData object with attributes:
            - ``x``          (N, node_in_dim)     node features
            - ``edge_attr``  (E, edge_in_dim)      edge features
            - ``u``          (B_graphs, global_in_dim) global features
            - ``edge_index`` (2, E)
            - ``pos``        (N, 3)               node coordinates
            - ``elem_conn``  (E_elem, 10)          element connectivity
            - ``batch``      (N,)                  node-to-graph mapping
                             (added automatically by PyG DataLoader)

        Returns
        -------
        dict with keys:
            ``u_pred``        (N, 3)   displacement
            ``sigma_pred``    (N, 6)   stress (Voigt)
            ``eps_corrected`` (N, 6)   corrected strain (Voigt)
            ``delta_eps``     (N, 6)   raw strain correction
            ``eps_physics``   (N, 6)   physics-only strain from B-matrix (detached)
            ``vm``            (N,)     von Mises stress
            ``sf``            (N,)     safety factor
        """
        # Handle single-graph case (no DataLoader batch dimension)
        batch: Optional[torch.Tensor] = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)

        # ------------------------------------------------------------------
        # 1. Encode inputs
        # ------------------------------------------------------------------
        h = self.node_encoder(data.x)                     # (N, hidden_dim)
        e = self.edge_encoder(data.edge_attr)              # (E, hidden_dim)
        u = self.global_encoder(data.u)                   # (B_graphs, hidden_dim)

        # ------------------------------------------------------------------
        # 2. Process (15 × MPNN + global broadcast)
        # ------------------------------------------------------------------
        # The updated global state is intentionally discarded: nothing
        # downstream of the processor consumes it. The displacement
        # decoder and stress_net operate on node/edge embeddings only.
        if self.training and h.requires_grad:
            import torch.utils.checkpoint as checkpoint

            def proc_forward(h_, e_, u_):
                return self.processor(h_, e_, data.edge_index, u_, batch)

            h, e, _u_final = checkpoint.checkpoint(
                proc_forward, h, e, u, use_reentrant=False
            )
        else:
            h, e, _u_final = self.processor(h, e, data.edge_index, u, batch)

        # ------------------------------------------------------------------
        # 3. Predict displacement
        # ------------------------------------------------------------------
        u_pred = self.displacement_decoder(h)              # (N, 3)

        # ------------------------------------------------------------------
        # 4. Physics bridge — strain only (B-matrix, computed once)
        #    eps_physics is already detached (computed from u_pred.detach())
        # ------------------------------------------------------------------
        eps_physics = self.physics_bridge.compute_strain(
            u_pred, data.pos, data.elem_conn,
        )

        # ------------------------------------------------------------------
        # 5. Stress net → sigma_pred, eps_corrected, delta_eps
        # ------------------------------------------------------------------
        sigma_pred, eps_corrected, delta_eps = self.stress_net(
            eps_physics, h, e, data.edge_index
        )

        # ------------------------------------------------------------------
        # 6. Compute VM and SF from sigma_pred (differentiable)
        # ------------------------------------------------------------------
        vm, sf = self.physics_bridge.compute_vm_sf(sigma_pred)

        return {
            "u_pred": u_pred,
            "sigma_pred": sigma_pred,
            "eps_corrected": eps_corrected,
            "delta_eps": delta_eps,
            "eps_physics": eps_physics,
            "vm": vm,
            "sf": sf,
        }
