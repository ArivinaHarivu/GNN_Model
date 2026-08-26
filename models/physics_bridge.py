"""physics_bridge.py — nodal-strain physics bridge for tet10 elements.

Replaces the earlier centroid-evaluated B-matrix bridge. That design
evaluated the strain-displacement operator once per element, at the
element centroid (L1=L2=L3=L4=1/4). For tet10 (quadratic) elements this
is a documented dead spot: every corner node's shape-function gradient
vanishes identically at the centroid (dN_corner/dL_corner = 4L-1 = 0 at
L=1/4), so the centroid B-matrix's corner-node columns are exactly zero.
Displacement errors at corner nodes therefore produced *zero* physics-
consistency signal — only the 6 mid-edge nodes fed the strain/stress/VM
losses, silently under-constraining 4 of 10 nodes per element, worst of
all at stress concentrations (fillets, holes) where corners matter most.

Fix: evaluate the B-matrix at *each node's own natural coordinate*
instead of the shared centroid. A node's own shape function has a
strong, non-vanishing gradient right at its own location (that's what
makes it that node's basis function), so every node — corner or
mid-edge — gets full sensitivity to its own predicted displacement.
Each node participates in several elements; we scatter-average its
per-element local-strain estimate into a single global nodal field.

Contract
--------
- Zero trainable parameters. This module is pure geometry + linear
  algebra; it must never own an nn.Parameter.
- Detached-gradient w.r.t. geometry. The Jacobian / B-matrix is built
  from ``pos`` (ground-truth, fixed mesh coordinates — data, not a
  model output), so it carries no gradient path on its own. The only
  quantity that requires grad is ``u_pred``. Do not pass a
  geometry tensor that requires_grad into this module; assert against
  it defensively below.
- Output is a genuine (N, 6) *nodal* strain field (Voigt engineering
  strain: [exx, eyy, ezz, gxy, gyz, gxz]), not a per-element field
  broadcast back to nodes.

Node / element convention (tet10, VTK_QUADRATIC_TETRA / meshio "tetra10"
ordering — matches what fenicsx_h5_parser / meshio produce):
    local index 0,1,2,3 : corner nodes
    local index 4       : mid-edge node on edge (0,1)
    local index 5       : mid-edge node on edge (1,2)
    local index 6       : mid-edge node on edge (0,2)
    local index 7       : mid-edge node on edge (0,3)
    local index 8       : mid-edge node on edge (1,3)
    local index 9       : mid-edge node on edge (2,3)

``elem_conn`` must therefore be the **tet10** connectivity (E, 10), not
the tet4 corner-only connectivity. See dataloader.py's
``_extract_tet10_edges`` / ``Facets_tet10`` handling.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Natural (volume) coordinates (r, s, t) = (L1, L2, L3); L4 = 1 - r - s - t,
# at which each of the 10 local nodes sits. This is where we *evaluate* the
# B-matrix for that node's row-block contribution.
# ---------------------------------------------------------------------------
_NODE_NATURAL_COORDS = torch.tensor(
    [
        [1.0, 0.0, 0.0],  # 0  corner L1
        [0.0, 1.0, 0.0],  # 1  corner L2
        [0.0, 0.0, 1.0],  # 2  corner L3
        [0.0, 0.0, 0.0],  # 3  corner L4
        [0.5, 0.5, 0.0],  # 4  edge (0,1)
        [0.0, 0.5, 0.5],  # 5  edge (1,2)
        [0.5, 0.0, 0.5],  # 6  edge (0,2)
        [0.5, 0.0, 0.0],  # 7  edge (0,3)
        [0.0, 0.5, 0.0],  # 8  edge (1,3)
        [0.0, 0.0, 0.5],  # 9  edge (2,3)
    ],
    dtype=torch.float64,
)


def _tet10_shape_grads_natural(rst: torch.Tensor) -> torch.Tensor:
    """dN_i/d(r,s,t) for all 10 tet10 shape functions at one natural point.

    Parameters
    ----------
    rst : torch.Tensor
        Shape ``(3,)`` — a single (r, s, t) evaluation point.

    Returns
    -------
    torch.Tensor
        Shape ``(10, 3)`` — row i is [dNi/dr, dNi/ds, dNi/dt].
    """
    r, s, t = rst[0], rst[1], rst[2]
    l1, l2, l3 = r, s, t
    l4 = 1.0 - r - s - t

    grads = torch.zeros((10, 3), dtype=rst.dtype)

    # Corners: N_i = L_i (2 L_i - 1)
    grads[0, 0] = 4 * l1 - 1  # dN0/dr
    grads[1, 1] = 4 * l2 - 1  # dN1/ds
    grads[2, 2] = 4 * l3 - 1  # dN2/dt
    d_l4 = 1 - 4 * l4
    grads[3, 0] = d_l4
    grads[3, 1] = d_l4
    grads[3, 2] = d_l4

    # Mid-edge: N = 4 * L_a * L_b
    # edge (0,1) -> 4 L1 L2
    grads[4, 0] = 4 * l2
    grads[4, 1] = 4 * l1
    grads[4, 2] = 0.0
    # edge (1,2) -> 4 L2 L3
    grads[5, 0] = 0.0
    grads[5, 1] = 4 * l3
    grads[5, 2] = 4 * l2
    # edge (0,2) -> 4 L1 L3
    grads[6, 0] = 4 * l3
    grads[6, 1] = 0.0
    grads[6, 2] = 4 * l1
    # edge (0,3) -> 4 L1 L4
    grads[7, 0] = 4 * (l4 - l1)
    grads[7, 1] = -4 * l1
    grads[7, 2] = -4 * l1
    # edge (1,3) -> 4 L2 L4
    grads[8, 0] = -4 * l2
    grads[8, 1] = 4 * (l4 - l2)
    grads[8, 2] = -4 * l2
    # edge (2,3) -> 4 L3 L4
    grads[9, 0] = -4 * l3
    grads[9, 1] = -4 * l3
    grads[9, 2] = 4 * (l4 - l3)

    return grads


# Precompute the 10 reference-gradient tables (one per evaluation node),
# stacked as (10 eval-points, 10 shape-fns, 3).
_DN_REF_ALL = torch.stack(
    [_tet10_shape_grads_natural(_NODE_NATURAL_COORDS[k]) for k in range(10)],
    dim=0,
).to(torch.float32)  # (10, 10, 3)


def _voigt_b_rows(dn_phys: torch.Tensor) -> torch.Tensor:
    """Assemble the (6, 30) strain-displacement B-matrix from physical grads.

    Parameters
    ----------
    dn_phys : torch.Tensor
        Shape ``(..., 10, 3)`` — [dNi/dx, dNi/dy, dNi/dz] per local node.

    Returns
    -------
    torch.Tensor
        Shape ``(..., 6, 30)``. Voigt order: [xx, yy, zz, xy, yz, xz].
    """
    lead = dn_phys.shape[:-2]
    B = dn_phys.new_zeros(*lead, 6, 30)
    dx = dn_phys[..., 0]  # (..., 10)
    dy = dn_phys[..., 1]
    dz = dn_phys[..., 2]

    for i in range(10):
        c = 3 * i
        B[..., 0, c + 0] = dx[..., i]
        B[..., 1, c + 1] = dy[..., i]
        B[..., 2, c + 2] = dz[..., i]
        B[..., 3, c + 0] = dy[..., i]
        B[..., 3, c + 1] = dx[..., i]
        B[..., 4, c + 1] = dz[..., i]
        B[..., 4, c + 2] = dy[..., i]
        B[..., 5, c + 0] = dz[..., i]
        B[..., 5, c + 2] = dx[..., i]

    return B


def compute_nodal_strain(
    pos: torch.Tensor,
    elem_conn: torch.Tensor,
    u_pred: torch.Tensor,
) -> torch.Tensor:
    """Genuine per-node strain field via own-node B-matrix evaluation.

    For every tet10 element and every one of its 10 local nodes, the
    B-matrix is evaluated at *that node's own* natural coordinate (not
    the shared centroid), producing a local strain estimate that is
    fully sensitive to that node's predicted displacement. Each global
    node accumulates one such estimate per incident element; the final
    nodal field is the mean across incident elements.

    Parameters
    ----------
    pos : torch.Tensor
        ``(N, 3)`` ground-truth nodal coordinates. Must not require grad —
        this is fixed mesh geometry, not a model output.
    elem_conn : torch.Tensor
        ``(E, 10)`` tet10 connectivity (long), 0-indexed into ``pos``.
    u_pred : torch.Tensor
        ``(N, 3)`` predicted nodal displacements (requires grad).

    Returns
    -------
    torch.Tensor
        ``(N, 6)`` nodal strain field, Voigt order [xx, yy, zz, xy, yz, xz].
    """
    if pos.requires_grad:
        raise ValueError(
            "physics_bridge.compute_nodal_strain: `pos` must be fixed "
            "geometry (requires_grad=False). Passing model-predicted "
            "geometry here would silently break the detached-gradient "
            "contract this bridge relies on."
        )

    device = pos.device
    dtype = u_pred.dtype
    N = pos.shape[0]
    E = elem_conn.shape[0]

    dn_ref_all = _DN_REF_ALL.to(device=device, dtype=dtype)  # (10, 10, 3)

    elem_pos = pos[elem_conn]  # (E, 10, 3)
    elem_u = u_pred[elem_conn]  # (E, 10, 3)

    # Jacobian at each of the 10 evaluation points, for every element:
    # J[e, k, a, b] = d(x_a) / d(nat_b), evaluated at eval-point k
    #              = sum_i dNi/d(nat_b)|_k * elem_pos[e, i, a]
    J = torch.einsum("kib,eia->ekab", dn_ref_all, elem_pos)  # (E, 10, 3, 3)

    J_inv = torch.linalg.pinv(J)  # (E, 10, 3, 3), pinv for singular robustness

    # dNi/dx_a = sum_b (J^{-1})[b, a] * dNi/d(nat_b)
    dn_phys = torch.einsum("ekba,kib->ekia", J_inv, dn_ref_all)  # (E, 10, 10, 3)

    # Local strain at each of the 10 eval points, per element:
    B = _voigt_b_rows(dn_phys)  # (E, 10, 6, 30)
    u_flat = elem_u.reshape(E, 1, 30, 1).expand(E, 10, 30, 1)  # broadcast over k
    eps_local = torch.matmul(B, u_flat).squeeze(-1)  # (E, 10, 6)

    # Scatter-average: eval point k in element e is global node elem_conn[e, k].
    flat_idx = elem_conn.reshape(-1)  # (E*10,)
    flat_eps = eps_local.reshape(-1, 6)  # (E*10, 6)

    eps_sum = pos.new_zeros(N, 6)
    counts = pos.new_zeros(N, 1)
    eps_sum.index_add_(0, flat_idx, flat_eps)
    counts.index_add_(0, flat_idx, pos.new_ones(flat_idx.shape[0], 1))

    counts = counts.clamp_min(1.0)
    eps_nodal = eps_sum / counts
    return eps_nodal


def hookes_law_stress(
    eps: torch.Tensor,
    E: float,
    nu: float,
) -> torch.Tensor:
    """Isotropic linear-elastic stress from Voigt engineering strain.

    Parameters
    ----------
    eps : torch.Tensor
        ``(N, 6)`` Voigt strain [xx, yy, zz, xy, yz, xz] (engineering shear).
    E : float
        Young's modulus.
    nu : float
        Poisson's ratio.

    Returns
    -------
    torch.Tensor
        ``(N, 6)`` Voigt stress, same component order.
    """
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))

    exx, eyy, ezz = eps[:, 0], eps[:, 1], eps[:, 2]
    gxy, gyz, gxz = eps[:, 3], eps[:, 4], eps[:, 5]
    trace = exx + eyy + ezz

    sxx = lam * trace + 2 * mu * exx
    syy = lam * trace + 2 * mu * eyy
    szz = lam * trace + 2 * mu * ezz
    sxy = mu * gxy
    syz = mu * gyz
    sxz = mu * gxz

    return torch.stack([sxx, syy, szz, sxy, syz, sxz], dim=-1)


def von_mises_from_stress(sigma: torch.Tensor) -> torch.Tensor:
    """Von Mises equivalent stress from Voigt stress.

    Parameters
    ----------
    sigma : torch.Tensor
        ``(N, 6)`` Voigt stress [xx, yy, zz, xy, yz, xz].

    Returns
    -------
    torch.Tensor
        ``(N,)`` von Mises stress.
    """
    sxx, syy, szz = sigma[:, 0], sigma[:, 1], sigma[:, 2]
    sxy, syz, sxz = sigma[:, 3], sigma[:, 4], sigma[:, 5]
    vm2 = 0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
        + 6 * (sxy ** 2 + syz ** 2 + sxz ** 2)
    )
    return torch.sqrt(torch.clamp(vm2, min=0.0))


class PhysicsBridge(nn.Module):
    """Zero-parameter module wrapper matching MeshGraphNet's forward contract.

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
        self.register_buffer("_E", torch.tensor(E, dtype=torch.float32))
        self.register_buffer("_nu", torch.tensor(nu, dtype=torch.float32))
        self.yield_strength = float(yield_strength)

    def compute_strain(
        self,
        u_pred: torch.Tensor,
        pos: torch.Tensor,
        elem_conn: torch.Tensor,
    ) -> torch.Tensor:
        """Strain-only computation (Step 4 in MeshGraphNet).

        Detaches ``u_pred`` internally per ADR-005.
        """
        with torch.no_grad():
            return compute_nodal_strain(pos, elem_conn, u_pred.detach())

    def compute_vm_sf(
        self, sigma_pred: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute von Mises stress and safety factor from predicted stress."""
        vm = von_mises_from_stress(sigma_pred)
        sf = self.yield_strength / (vm + 1e-12)
        return vm, sf

    def forward(
        self,
        u_pred: torch.Tensor,
        pos: torch.Tensor,
        elem_conn: torch.Tensor,
        sigma_pred: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps_physics = self.compute_strain(u_pred, pos, elem_conn)
        vm, sf = self.compute_vm_sf(sigma_pred)
        return eps_physics, vm, sf


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

def _single_regular_tet10():
    corners = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    edge_pairs = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    mid = torch.stack([(corners[a] + corners[b]) / 2 for a, b in edge_pairs])
    pos = torch.cat([corners, mid], dim=0).to(torch.float32)  # (10, 3)
    elem_conn = torch.arange(10).unsqueeze(0)  # (1, 10)
    return pos, elem_conn


def _test_rigid_translation():
    pos, elem_conn = _single_regular_tet10()
    u = torch.ones(10, 3) * 0.37
    eps = compute_nodal_strain(pos, elem_conn, u)
    assert torch.allclose(eps, torch.zeros_like(eps), atol=1e-5), eps
    print("[PASS] rigid translation -> zero strain everywhere")


def _test_uniform_stretch():
    pos, elem_conn = _single_regular_tet10()
    stretch = 0.02
    u = pos.clone() * torch.tensor([stretch, 0.0, 0.0])
    eps = compute_nodal_strain(pos, elem_conn, u)
    expected = torch.zeros(6)
    expected[0] = stretch
    assert torch.allclose(eps, expected.expand_as(eps), atol=1e-5), eps
    print("[PASS] uniform stretch -> correct constant exx at every node")


def _test_corner_sensitivity():
    pos, elem_conn = _single_regular_tet10()
    u = torch.zeros(10, 3, requires_grad=True)
    eps = compute_nodal_strain(pos, elem_conn, u)
    loss = eps[0].sum()
    loss.backward()
    grad_corner0 = u.grad[0]
    assert torch.any(grad_corner0.abs() > 1e-6), "corner node 0 has ZERO sensitivity"
    print(f"[PASS] corner-node sensitivity restored: grad at node0 = {grad_corner0.tolist()}")


if __name__ == "__main__":
    _test_rigid_translation()
    _test_uniform_stretch()
    _test_corner_sensitivity()
    print("\nAll physics_bridge self-tests passed.")

