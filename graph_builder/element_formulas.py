"""
element_formulas.py

Per-element-type shape-function-derivative (B-matrix) registry for
deterministic strain computation.

The B-matrix relates nodal displacements to element strain:
    ε = B · u

where u is the flattened vector of nodal displacements and ε is the
strain vector in Voigt notation.

Each element type has a dedicated B-matrix function. This module uses
centroid-only evaluation for isoparametric elements (quad, hexahedron),
with the architecture designed to support Gauss-point integration later.

Supported element types:
    - triangle  (2D CST — constant strain triangle)
    - quad      (2D bilinear, centroid evaluation)
    - tetra     (3D linear — constant strain tetrahedron)
    - tetra10   (3D quadratic 10-node tetrahedron, centroid evaluation)
    - hexahedron (3D trilinear, centroid evaluation)

This module is NumPy-only. See ADR-005 decision #2.
"""

from typing import Callable, Dict

import numpy as np


# Type alias for B-matrix functions
BMatrixFn = Callable[[np.ndarray], np.ndarray]


# ======================================================================
# Public API
# ======================================================================

def compute_b_matrix(
    element_type: str,
    node_coords: np.ndarray,
) -> np.ndarray:
    """
    Compute the strain–displacement (B) matrix for a single element.

    Parameters
    ----------
    element_type : str
        One of the supported element types (e.g. ``"triangle"``,
        ``"tetra"``).
    node_coords : np.ndarray
        Coordinates of the element's nodes, shape
        ``(nodes_per_element, ndim)`` where ``ndim`` is 2 or 3.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(strain_dim, ndim * nodes_per_element)``.

        - **2D elements:** ``strain_dim = 3`` (εxx, εyy, γxy).
        - **3D elements:** ``strain_dim = 6`` (εxx, εyy, εzz, γxy, γyz, γxz).
    """
    fn = _get_b_matrix_fn(element_type)
    return fn(node_coords)


def compute_element_strain(
    element_type: str,
    node_coords: np.ndarray,
    node_displacements: np.ndarray,
) -> np.ndarray:
    """
    Compute strain for a single element from nodal displacements.

    Parameters
    ----------
    element_type : str
        Element type string.
    node_coords : np.ndarray
        Element node coordinates, shape ``(nodes_per_element, ndim)``.
    node_displacements : np.ndarray
        Element nodal displacement vectors, shape
        ``(nodes_per_element, ndim)``.

    Returns
    -------
    np.ndarray
        Strain vector in Voigt notation:

        - **2D:** shape ``(3,)`` → ``[εxx, εyy, γxy]``.
        - **3D:** shape ``(6,)`` → ``[εxx, εyy, εzz, γxy, γyz, γxz]``.
    """
    B = compute_b_matrix(element_type, node_coords)
    u_flat = node_displacements.ravel(order="C")  # [u1x, u1y, (u1z,) ...]
    return B @ u_flat


def get_supported_element_types():
    """Return the list of element types with B-matrix implementations."""
    return list(_B_MATRIX_REGISTRY.keys())


# ======================================================================
# B-matrix implementations
# ======================================================================

def _b_matrix_triangle(node_coords: np.ndarray) -> np.ndarray:
    """
    B-matrix for a 2D Constant Strain Triangle (CST, 3-node).

    Uses the direct analytical formula. Strain is constant over the
    entire element (hence "constant strain triangle").

    Parameters
    ----------
    node_coords : np.ndarray
        Shape ``(3, 2)`` — the (x, y) coordinates of the 3 vertices.
        If shape is ``(3, 3)``, the z-coordinate is ignored (projected
        to the xy-plane).

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(3, 6)``.
    """
    coords = node_coords[:, :2]  # project to 2D if 3D
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]

    # Twice the signed area
    two_A = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)

    if abs(two_A) < 1e-15:
        raise ValueError(
            "Degenerate triangle: area is effectively zero. "
            f"Node coordinates: {node_coords}"
        )

    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1

    B = np.array([
        [b1, 0,  b2, 0,  b3, 0 ],
        [0,  c1, 0,  c2, 0,  c3],
        [c1, b1, c2, b2, c3, b3],
    ], dtype=np.float64) / two_A

    return B


def _b_matrix_quad(node_coords: np.ndarray) -> np.ndarray:
    """
    B-matrix for a 2D bilinear quadrilateral (4-node), evaluated at
    the centroid (ξ=0, η=0).

    Parameters
    ----------
    node_coords : np.ndarray
        Shape ``(4, 2)`` or ``(4, 3)`` — the (x, y[, z]) coordinates.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(3, 8)``.
    """
    coords = node_coords[:, :2]

    # Shape function derivatives at centroid (ξ=0, η=0)
    dN_dxi = np.array([
        [-0.25, -0.25],
        [ 0.25, -0.25],
        [ 0.25,  0.25],
        [-0.25,  0.25],
    ], dtype=np.float64)

    return _isoparametric_b_matrix_2d(coords, dN_dxi)


def _b_matrix_tetra(node_coords: np.ndarray) -> np.ndarray:
    """
    B-matrix for a 3D linear tetrahedron (4-node).

    Strain is constant over the element (constant strain tetrahedron).

    Parameters
    ----------
    node_coords : np.ndarray
        Shape ``(4, 3)``.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(6, 12)``.
    """
    # Shape function derivatives in natural coordinates (ξ, η, ζ)
    # N1 = 1 - ξ - η - ζ,  N2 = ξ,  N3 = η,  N4 = ζ
    dN_dxi = np.array([
        [-1.0, -1.0, -1.0],
        [ 1.0,  0.0,  0.0],
        [ 0.0,  1.0,  0.0],
        [ 0.0,  0.0,  1.0],
    ], dtype=np.float64)

    return _isoparametric_b_matrix_3d(node_coords, dN_dxi)


def _b_matrix_tetra10(node_coords: np.ndarray) -> np.ndarray:
    """
    B-matrix for a 3D quadratic tetrahedron (10-node), evaluated at
    the centroid (ξ = η = ζ = 1/4).

    The 10 shape functions for the quadratic tetrahedron are:
        L1 = 1 - ξ - η - ζ  (barycentric coordinate for node 0)
        L2 = ξ               (barycentric coordinate for node 1)
        L3 = η               (barycentric coordinate for node 2)
        L4 = ζ               (barycentric coordinate for node 3)

    Corner nodes (0-3):
        N1 = L1(2L1 - 1),  N2 = L2(2L2 - 1),
        N3 = L3(2L3 - 1),  N4 = L4(2L4 - 1)

    Mid-edge nodes (4-9, VTK/meshio ordering):
        N5 = 4 L1 L2,   (edge 0-1)
        N6 = 4 L2 L3,   (edge 1-2)
        N7 = 4 L1 L3,   (edge 0-2)
        N8 = 4 L1 L4,   (edge 0-3)
        N9 = 4 L2 L4,   (edge 1-3)
        N10 = 4 L3 L4   (edge 2-3)

    At the centroid (L1 = L2 = L3 = L4 = 1/4), corner shape function
    derivatives are identically zero (∂Ni/∂L_i = 4L_i - 1 = 0).
    Because quadratic tet strain fields are linear, the centroid evaluation
    is algebraically identical to the 4-point Gauss volume average:
        \\bar{ε} = (1/V) \\int_V ε dV ≡ ε(centroid).
    Thus, any cell-averaged (DG0) strain representation is independent of
    corner node displacements, which are supervised via nodal displacement
    loss L_u (see ADR-008).

    Parameters
    ----------
    node_coords : np.ndarray
        Shape ``(10, 3)``.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(6, 30)``.
    """
    # Centroid in barycentric coordinates: L1=L2=L3=L4 = 1/4
    # dN/dξ evaluated at centroid, shape (10, 3)
    # Columns are [∂N/∂ξ, ∂N/∂η, ∂N/∂ζ]
    #
    # Corner node derivatives (dNi/dξj):
    #   dN1/dξ = 4L1 - 1 (times -1 for chain rule on L1)
    #   At centroid (L_all=1/4): 4*0.25-1 = 0  →  dN1/dξ = 0*(-1) = 0
    #   Wait — let's be precise:
    #   N1 = L1(2L1-1), L1 = 1-ξ-η-ζ
    #   ∂N1/∂ξ = (2L1-1)·(-1) + L1·2·(-1) = -(2L1-1) - 2L1 = -(4L1-1)
    #   At centroid: -(4·0.25 - 1) = 0
    #   Similarly for N2: N2 = L2(2L2-1), L2 = ξ
    #   ∂N2/∂ξ = (2L2-1) + 2L2 = 4L2-1
    #   At centroid: 4·0.25 - 1 = 0
    #   So all corner node derivatives are ZERO at centroid.
    #
    # Mid-edge node derivatives:
    #   N5 = 4L1L2 = 4(1-ξ-η-ζ)ξ
    #   ∂N5/∂ξ = 4(1-2ξ-η-ζ) = 4(L1-L2)  →  at centroid: 4(0.25-0.25)=0
    #   ∂N5/∂η = 4(-ξ)        = -4L2      →  at centroid: -4·0.25 = -1
    #   ∂N5/∂ζ = 4(-ξ)        = -4L2      →  at centroid: -4·0.25 = -1
    #
    # Systematic derivation for all 10 nodes at centroid:
    dN_dxi = np.array([
        # Corner nodes: all zero at centroid
        [ 0.0,  0.0,  0.0],  # N1: L1(2L1-1), derivatives -(4L1-1)·∂L1/∂ξ_j
        [ 0.0,  0.0,  0.0],  # N2: L2(2L2-1)
        [ 0.0,  0.0,  0.0],  # N3: L3(2L3-1)
        [ 0.0,  0.0,  0.0],  # N4: L4(2L4-1)
        # Mid-edge nodes at centroid (L_all = 1/4)
        # N5 = 4L1L2: ∂/∂ξ=4(L1-L2)=0, ∂/∂η=-4L2=-1, ∂/∂ζ=-4L2=-1
        [ 0.0, -1.0, -1.0],  # N5 (edge 0-1)
        # N6 = 4L2L3: ∂/∂ξ=4L3=1, ∂/∂η=4L2=1, ∂/∂ζ=0
        [ 1.0,  1.0,  0.0],  # N6 (edge 1-2)
        # N7 = 4L1L3: ∂/∂ξ=-4L3=-1, ∂/∂η=4(L1-L3)=0, ∂/∂ζ=-4L3=-1
        [-1.0,  0.0, -1.0],  # N7 (edge 0-2)
        # N8 = 4L1L4: ∂/∂ξ=-4L4=-1, ∂/∂η=-4L4=-1, ∂/∂ζ=4(L1-L4)=0
        [-1.0, -1.0,  0.0],  # N8 (edge 0-3)
        # N9 = 4L2L4: ∂/∂ξ=4L4=1, ∂/∂η=0, ∂/∂ζ=4L2=1
        [ 1.0,  0.0,  1.0],  # N9 (edge 1-3)
        # N10 = 4L3L4: ∂/∂ξ=0, ∂/∂η=4L4=1, ∂/∂ζ=4L3=1
        [ 0.0,  1.0,  1.0],  # N10 (edge 2-3)
    ], dtype=np.float64)

    return _isoparametric_b_matrix_3d(node_coords, dN_dxi)


def _b_matrix_hexahedron(node_coords: np.ndarray) -> np.ndarray:
    """
    B-matrix for a 3D trilinear hexahedron (8-node), evaluated at
    the centroid (ξ=0, η=0, ζ=0).

    Parameters
    ----------
    node_coords : np.ndarray
        Shape ``(8, 3)``.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(6, 24)``.
    """
    # Shape function derivatives at centroid (ξ=η=ζ=0)
    # N_i = (1 ± ξ)(1 ± η)(1 ± ζ) / 8
    # At centroid, ∂N_i/∂ξ = ±1 * 1 * 1 / 8 = ±1/8
    dN_dxi = np.array([
        [-1, -1, -1],
        [ 1, -1, -1],
        [ 1,  1, -1],
        [-1,  1, -1],
        [-1, -1,  1],
        [ 1, -1,  1],
        [ 1,  1,  1],
        [-1,  1,  1],
    ], dtype=np.float64) / 8.0

    return _isoparametric_b_matrix_3d(node_coords, dN_dxi)


# ======================================================================
# B-matrix registry
# ======================================================================

_B_MATRIX_REGISTRY: Dict[str, BMatrixFn] = {
    "triangle": _b_matrix_triangle,
    "quad": _b_matrix_quad,
    "tetra": _b_matrix_tetra,
    "tetra10": _b_matrix_tetra10,
    "hexahedron": _b_matrix_hexahedron,
}


def _get_b_matrix_fn(element_type: str) -> BMatrixFn:
    """
    Look up the B-matrix function for a given element type.

    Raises
    ------
    ValueError
        If the element type has no registered B-matrix implementation.
    """
    fn = _B_MATRIX_REGISTRY.get(element_type)
    if fn is None:
        raise ValueError(
            f"No B-matrix implementation for element type '{element_type}'. "
            f"Supported: {sorted(_B_MATRIX_REGISTRY.keys())}"
        )
    return fn


# ======================================================================
# Isoparametric helpers
# ======================================================================

def _isoparametric_b_matrix_2d(
    node_coords: np.ndarray,
    dN_dxi: np.ndarray,
) -> np.ndarray:
    """
    Build the 2D B-matrix from isoparametric shape function derivatives.

    Parameters
    ----------
    node_coords : np.ndarray
        Physical coordinates, shape ``(num_nodes, 2)``.
    dN_dxi : np.ndarray
        Shape function derivatives w.r.t. natural coordinates,
        shape ``(num_nodes, 2)`` — each row is
        ``[∂N_i/∂ξ, ∂N_i/∂η]``.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(3, 2 * num_nodes)``.
    """
    num_nodes = node_coords.shape[0]

    # Jacobian: J[i,j] = ∂x_j / ∂ξ_i = Σ_k (∂N_k/∂ξ_i) · x_{k,j}
    J = dN_dxi.T @ node_coords  # (2, 2)

    det_J = np.linalg.det(J)
    if abs(det_J) < 1e-15:
        raise ValueError(
            f"Degenerate element: Jacobian determinant ≈ 0 ({det_J:.2e})"
        )

    # Shape function derivatives in physical coordinates
    # dN_dx = dN_dxi @ J^{-1}    shape (num_nodes, 2)
    J_inv = np.linalg.inv(J)
    dN_dx = dN_dxi @ J_inv

    # Assemble B-matrix
    # ε = [εxx, εyy, γxy]
    # For node i:  B_i = [[∂N_i/∂x,  0       ],
    #                      [0,         ∂N_i/∂y ],
    #                      [∂N_i/∂y,  ∂N_i/∂x ]]
    B = np.zeros((3, 2 * num_nodes), dtype=np.float64)
    for i in range(num_nodes):
        dNi_dx = dN_dx[i, 0]
        dNi_dy = dN_dx[i, 1]
        col = 2 * i
        B[0, col]     = dNi_dx
        B[1, col + 1] = dNi_dy
        B[2, col]     = dNi_dy
        B[2, col + 1] = dNi_dx

    return B


def _isoparametric_b_matrix_3d(
    node_coords: np.ndarray,
    dN_dxi: np.ndarray,
) -> np.ndarray:
    """
    Build the 3D B-matrix from isoparametric shape function derivatives.

    Parameters
    ----------
    node_coords : np.ndarray
        Physical coordinates, shape ``(num_nodes, 3)``.
    dN_dxi : np.ndarray
        Shape function derivatives w.r.t. natural coordinates,
        shape ``(num_nodes, 3)`` — each row is
        ``[∂N_i/∂ξ, ∂N_i/∂η, ∂N_i/∂ζ]``.

    Returns
    -------
    np.ndarray
        B-matrix, shape ``(6, 3 * num_nodes)``.
    """
    num_nodes = node_coords.shape[0]

    # Jacobian: J = dN_dxi^T @ node_coords    shape (3, 3)
    J = dN_dxi.T @ node_coords

    det_J = np.linalg.det(J)
    if abs(det_J) < 1e-15:
        raise ValueError(
            f"Degenerate element: Jacobian determinant ≈ 0 ({det_J:.2e})"
        )

    # Shape function derivatives in physical coordinates
    J_inv = np.linalg.inv(J)
    dN_dx = dN_dxi @ J_inv  # (num_nodes, 3)

    # Assemble B-matrix
    # ε = [εxx, εyy, εzz, γxy, γyz, γxz]
    # For node i:
    #   B_i = [[∂Ni/∂x,  0,        0       ],
    #          [0,        ∂Ni/∂y,   0       ],
    #          [0,        0,        ∂Ni/∂z  ],
    #          [∂Ni/∂y,   ∂Ni/∂x,  0       ],
    #          [0,        ∂Ni/∂z,   ∂Ni/∂y  ],
    #          [∂Ni/∂z,   0,        ∂Ni/∂x  ]]
    B = np.zeros((6, 3 * num_nodes), dtype=np.float64)
    for i in range(num_nodes):
        dNi_dx = dN_dx[i, 0]
        dNi_dy = dN_dx[i, 1]
        dNi_dz = dN_dx[i, 2]
        col = 3 * i
        B[0, col]     = dNi_dx
        B[1, col + 1] = dNi_dy
        B[2, col + 2] = dNi_dz
        B[3, col]     = dNi_dy
        B[3, col + 1] = dNi_dx
        B[4, col + 1] = dNi_dz
        B[4, col + 2] = dNi_dy
        B[5, col]     = dNi_dz
        B[5, col + 2] = dNi_dx

    return B
