"""
stress_net.py

Geometry-aware stress predictor.

Architecture (per the Module 3 handoff spec):

    eps_physics (N,6) — already detached
         |
    concat[eps_physics, h_node]  → (N, 134)
         |
    Delta_eps MLP: (134 → 6)     → Delta_eps  (N, 6)
         |
    eps_corrected = eps_physics + Delta_eps   ← elementwise SUM
         |
    concat[h_node, eps_corrected]  → (N, 134)
         |
    Linear(134 → 128)
         |
    MPNNBlock × 2–3  (use_global=False)
         |
    sigma MLP: (128 → 6)         → sigma_pred  (N, 6)  Voigt

Key design rules (from handoff):
    1. Strain enters BEFORE the local MP so the MP can compare a node's
       strain against its neighbours' strain and learn stress concentration
       corrections.
    2. eps_corrected = eps_physics + Delta_eps is a SUM, not a second
       concatenated vector — the correction has an explicit identity prior
       (Delta_eps should be small).
    3. Delta_eps MLP takes h_node as well as eps_physics — correction
       conditioned only on strain has no geometric context.
    4. Local MP uses use_global=False — h_node already carries global
       context from the main 15-layer processor; re-broadcasting would
       be redundant.

Gradient isolation:
    eps_physics.detach() is applied once in PhysicsBridge before this
    module is called. No additional detach is needed here.

Voigt order: [εxx, εyy, εzz, γxy, γyz, γxz]  /  [σxx, σyy, σzz, σxy, σyz, σxz]
"""

from typing import Tuple

import torch
import torch.nn as nn

from models.mlp import MLP
from models.processor import ProcessorStack

# Dimension of strain in Voigt notation (3D)
_STRAIN_DIM = 6
_STRESS_DIM = 6


class StressNet(nn.Module):
    """
    Predicts stress from GNN node embeddings and physics-derived strain.

    Parameters
    ----------
    hidden_dim : int
        Node embedding dimension from the main processor.
    local_mp_layers : int
        Number of local message-passing rounds (2–3 recommended).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        local_mp_layers: int = 3,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # ----------------------------------------------------------------
        # Δε MLP: takes [eps_physics (6), h_node (128)] → Delta_eps (6)
        # ----------------------------------------------------------------
        delta_eps_in = _STRAIN_DIM + hidden_dim  # 134
        self.delta_eps_mlp = MLP(
            delta_eps_in, _STRAIN_DIM, hidden_dim=hidden_dim, num_layers=2
        )

        # ----------------------------------------------------------------
        # Projection: [h_node (128), eps_corrected (6)] → (128)
        # ----------------------------------------------------------------
        proj_in = hidden_dim + _STRAIN_DIM  # 134
        self.input_proj = nn.Linear(proj_in, hidden_dim)

        # ----------------------------------------------------------------
        # Local MP — reuses MPNNBlock with use_global=False
        # ----------------------------------------------------------------
        self.local_mp = ProcessorStack(
            hidden_dim=hidden_dim,
            num_layers=local_mp_layers,
            use_global=False,
        )

        # ----------------------------------------------------------------
        # σ output MLP: (128) → (6)
        # ----------------------------------------------------------------
        self.sigma_mlp = MLP(
            hidden_dim, _STRESS_DIM, hidden_dim=hidden_dim, num_layers=2
        )

    def forward(
        self,
        eps_physics: torch.Tensor,
        h_node: torch.Tensor,
        e_edge: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        eps_physics : torch.Tensor
            Per-node physics strain (from B-matrix), shape ``(N, 6)``.
            Must be detached — no gradient flows through this tensor.
        h_node : torch.Tensor
            Final node embeddings from the main processor, shape
            ``(N, hidden_dim)``.
        e_edge : torch.Tensor
            Final edge embeddings from the main processor, shape
            ``(E, hidden_dim)``.  Used as initial edge state for the
            local MP.
        edge_index : torch.Tensor
            Directed edge index, shape ``(2, E)``.

        Returns
        -------
        sigma_pred : torch.Tensor
            Predicted stress in Voigt notation, shape ``(N, 6)``.
        eps_corrected : torch.Tensor
            Corrected strain, shape ``(N, 6)``.
            = eps_physics + Delta_eps.
        delta_eps : torch.Tensor
            Raw strain correction, shape ``(N, 6)``.
            Supervised by L_eps_corr.  Its norm is a diagnostic for
            how much error comes from the displacement prediction vs.
            the stress-mapping.
        """
        # ------------------------------------------------------------------
        # Step 1 — Compute strain correction Δε
        # ------------------------------------------------------------------
        # Condition on both strain value AND local geometry (via h_node).
        delta_eps_input = torch.cat([eps_physics, h_node], dim=-1)  # (N, 134)
        delta_eps = self.delta_eps_mlp(delta_eps_input)              # (N, 6)

        # Explicit identity prior: correction is a residual on top of physics
        eps_corrected = eps_physics + delta_eps                      # (N, 6)

        # ------------------------------------------------------------------
        # Step 2 — Project combined features into hidden space
        # ------------------------------------------------------------------
        proj_input = torch.cat([h_node, eps_corrected], dim=-1)      # (N, 134)
        h = torch.relu(self.input_proj(proj_input))                  # (N, 128)

        # ------------------------------------------------------------------
        # Step 3 — Local message passing (geometry-aware neighbourhood)
        # ------------------------------------------------------------------
        # use_global=False: no global state, no batch argument needed
        h, _, _ = self.local_mp(h, e_edge, edge_index)

        # ------------------------------------------------------------------
        # Step 4 — Predict stress
        # ------------------------------------------------------------------
        sigma_pred = self.sigma_mlp(h)                               # (N, 6)

        return sigma_pred, eps_corrected, delta_eps
