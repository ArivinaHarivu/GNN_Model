"""
physics_bridge.py

Deterministic physics computations that bridge the GNN's displacement
prediction to strain, von Mises stress, and safety factor.

This module contains ZERO trainable parameters. It implements:

    u_pred  →  ε_physics  (B-matrix, linear tetrahedra, vectorised torch)
    σ_pred  →  VM         (von Mises formula, torch)
    VM      →  SF         (yield_strength / VM, torch)

Design decisions
----------------
- The B-matrix strain computation is implemented entirely in PyTorch
  (no NumPy), enabling GPU execution and avoiding CPU round-trips during
  training. The formula matches ``graph_builder/element_formulas.py``
  exactly — any divergence is a bug.

- ``u_pred`` is detached before the B-matrix computation. This cuts the
  gradient graph at this point (ADR-005 Decision #5): the displacement
  decoder is supervised only by L_u; stress/strain losses do not
  backpropagate into u_pred through the physics bridge.

- ``ε_physics`` is returned already detached. ``stress_net.py`` receives
  it in this state — no second ``.detach()`` is required there.

- The von Mises and safety factor computations are thin wrappers around
  ``models/differentiable_postprocess.py``. They ARE differentiable
  with respect to σ_pred (gradients flow back to stress_net).

Voigt order (project-wide): [εxx, εyy, εzz, γxy, γyz, γxz]
"""

from typing import Tuple

import torch
import torch.nn as nn

from models.differentiable_postprocess import safety_factor_torch, von_mises_torch


# dN/dξ for the linear tetrahedron — constant, shape (4, 3).
# N1 = 1-ξ-η-ζ, N2 = ξ, N3 = η, N4 = ζ
_TETRA_DN_DXI = torch.tensor(
    [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=torch.float32,
)


class PhysicsBridge(nn.Module):
    """
    Wraps deterministic FEM physics in a zero-parameter nn.Module.

    Keeping it as an ``nn.Module`` (rather than plain functions) means it
    participates naturally in ``model.eval()`` / ``model.train()`` calls
    and can be inspected alongside the learnable components.

    Provides two separate methods instead of a single ``forward()`` to
    avoid redundant work — the B-matrix strain only needs to be computed
    once per forward pass, while VM/SF are computed later once sigma_pred
    is available.

    Parameters
    ----------
    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio (dimensionless).
    yield_strength : float
        Material yield strength (Pa), used for the safety factor.
    """

    def __init__(self, E: float, nu: float, yield_strength: float) -> None:
        super().__init__()
        # Register material constants as buffers so they move with the
        # module when .to(device) is called, without being nn.Parameters.
        self.register_buffer("_E", torch.tensor(E, dtype=torch.float32))
        self.register_buffer("_nu", torch.tensor(nu, dtype=torch.float32))
        self.yield_strength = float(yield_strength)

    def compute_strain(
        self,
        u_pred: torch.Tensor,
        pos: torch.Tensor,
        elem_conn: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-node strain via B-matrix (linear tetrahedra).

        ``u_pred`` is detached internally — gradients do NOT flow back
        to the displacement decoder through this path.

        Parameters
        ----------
        u_pred : torch.Tensor
            Predicted nodal displacements, shape ``(N, 3)``.
        pos : torch.Tensor
            Nodal coordinates, shape ``(N, 3)``.
        elem_conn : torch.Tensor
            Element connectivity, shape ``(E_elem, 4)``.

        Returns
        -------
        torch.Tensor
            Per-node strain in Voigt notation, shape ``(N, 6)``.
            Detached — no gradient.
        """
        return _compute_tetra_strain(u_pred.detach(), pos, elem_conn)

    def compute_vm_sf(
        self,
        sigma_pred: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute von Mises stress and safety factor from predicted stress.

        Gradients DO flow through this path back to sigma_pred.

        Parameters
        ----------
        sigma_pred : torch.Tensor
            Predicted stress in Voigt notation, shape ``(N, 6)``.

        Returns
        -------
        vm : torch.Tensor
            Von Mises stress per node, shape ``(N,)``.
        sf : torch.Tensor
            Safety factor per node, shape ``(N,)``.
        """
        vm = von_mises_torch(sigma_pred)
        sf = safety_factor_torch(vm, self.yield_strength)
        return vm, sf

    def forward(
        self,
        u_pred: torch.Tensor,
        pos: torch.Tensor,
        elem_conn: torch.Tensor,
        sigma_pred: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convenience method that computes strain, VM, and SF in one call.

        Prefer ``compute_strain`` + ``compute_vm_sf`` separately in the
        forward pass to avoid redundant B-matrix computation.

        Parameters
        ----------
        u_pred : torch.Tensor
            Predicted nodal displacements, shape ``(N, 3)``.
        pos : torch.Tensor
            Nodal coordinates, shape ``(N, 3)``.
        elem_conn : torch.Tensor
            Element connectivity, shape ``(E_elem, 4)``.
        sigma_pred : torch.Tensor
            Predicted stress in Voigt notation, shape ``(N, 6)``.

        Returns
        -------
        eps_physics : torch.Tensor
            Per-node strain, shape ``(N, 6)``. Detached.
        vm : torch.Tensor
            Von Mises stress, shape ``(N,)``.
        sf : torch.Tensor
            Safety factor, shape ``(N,)``.
        """
        eps_physics = self.compute_strain(u_pred, pos, elem_conn)
        vm, sf = self.compute_vm_sf(sigma_pred)
        return eps_physics, vm, sf


# ---------------------------------------------------------------------------
# Vectorised B-matrix strain — linear tetrahedra only
# ---------------------------------------------------------------------------


def _compute_tetra_strain(
    u: torch.Tensor,
    pos: torch.Tensor,
    elem_conn: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-node strain from nodal displacements via B-matrix
    (linear tetrahedra, vectorised).

    This is the torch equivalent of the NumPy loop in
    ``graph_builder/strain.py``, producing the same result for linear
    (constant-strain) tetrahedra.

    Parameters
    ----------
    u : torch.Tensor
        Nodal displacements, shape ``(N, 3)``. Should be detached.
    pos : torch.Tensor
        Nodal coordinates, shape ``(N, 3)``.
    elem_conn : torch.Tensor
        Element connectivity, shape ``(E_elem, 4)``.

    Returns
    -------
    torch.Tensor
        Per-node strain in Voigt notation ``[εxx, εyy, εzz, γxy, γyz, γxz]``,
        shape ``(N, 6)``.  Nodes shared by multiple elements are averaged.
    """
    if elem_conn.shape[0] == 0:
        return torch.zeros(u.shape[0], 6, dtype=u.dtype, device=u.device)

    E_elem = elem_conn.shape[0]
    device = u.device
    dtype = u.dtype

    # Shape function derivatives (constant for linear tet) — move to device
    dN_dxi = _TETRA_DN_DXI.to(device=device, dtype=dtype)  # (4, 3)

    # Element node coordinates: (E_elem, 4, 3)
    elem_pos = pos[elem_conn]

    # Jacobian: J[e] = dN_dxi.T @ elem_pos[e]  →  (E_elem, 3, 3)
    # einsum: 'ki, ekj -> eij'  (dN_dxi transposed contracted with elem_pos)
    J = torch.einsum("ki,ekj->eij", dN_dxi, elem_pos)

    # Invert Jacobians: (E_elem, 3, 3)
    # Using pinv instead of inv for robustness: degenerate elements
    # (zero volume) produce singular Jacobians. pinv returns a
    # zero-like inverse for those, yielding zero strain — safe and
    # detectable. Real meshes from the validator should never trigger
    # this, but it prevents crashes during testing and edge cases.
    J_inv = torch.linalg.pinv(J)

    # Shape function derivatives in physical space: (E_elem, 4, 3)
    # dN_dx[e,i,:] = dN_dxi[i,:] @ J_inv[e]
    dN_dx = torch.einsum("ki,eij->ekj", dN_dxi, J_inv)

    # Element displacements: (E_elem, 4, 3)
    elem_u = u[elem_conn]

    # Assemble B-matrix: (E_elem, 6, 12)
    B = torch.zeros(E_elem, 6, 12, dtype=dtype, device=device)
    for i in range(4):
        dNi_dx = dN_dx[:, i, 0]  # (E_elem,)
        dNi_dy = dN_dx[:, i, 1]
        dNi_dz = dN_dx[:, i, 2]
        c = 3 * i
        # Row 0: εxx = Σ dNi/dx * uix
        B[:, 0, c] = dNi_dx
        # Row 1: εyy = Σ dNi/dy * uiy
        B[:, 1, c + 1] = dNi_dy
        # Row 2: εzz = Σ dNi/dz * uiz
        B[:, 2, c + 2] = dNi_dz
        # Row 3: γxy = Σ (dNi/dy * uix + dNi/dx * uiy)
        B[:, 3, c] = dNi_dy
        B[:, 3, c + 1] = dNi_dx
        # Row 4: γyz = Σ (dNi/dz * uiy + dNi/dy * uiz)
        B[:, 4, c + 1] = dNi_dz
        B[:, 4, c + 2] = dNi_dy
        # Row 5: γxz = Σ (dNi/dz * uix + dNi/dx * uiz)
        B[:, 5, c] = dNi_dz
        B[:, 5, c + 2] = dNi_dx

    # Flatten displacements: (E_elem, 12)  [u1x, u1y, u1z, u2x, ...]
    u_flat = elem_u.reshape(E_elem, 12)

    # Per-element strain: ε = B @ u_flat  →  (E_elem, 6)
    eps_elem = torch.einsum("eij,ej->ei", B, u_flat)

    # Average element strains to nodes via scatter_add
    N = u.shape[0]
    strain_sum = torch.zeros(N, 6, dtype=dtype, device=device)
    count = torch.zeros(N, dtype=dtype, device=device)

    # Flatten elem_conn and eps_elem for vectorised scatter
    flat_conn = elem_conn.reshape(-1)                        # (E_elem * 4,)
    flat_eps = eps_elem.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 6)  # (E_elem*4, 6)

    strain_sum.scatter_add_(
        0,
        flat_conn.unsqueeze(-1).expand(-1, 6),
        flat_eps,
    )
    count.scatter_add_(
        0,
        flat_conn,
        torch.ones(E_elem * 4, dtype=dtype, device=device),
    )

    # Divide accumulated strain by element count (avoid ÷0 for isolated nodes)
    eps_nodal = strain_sum / count.unsqueeze(-1).clamp(min=1.0)

    return eps_nodal
