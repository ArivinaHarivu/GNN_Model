"""
strain.py

Deterministic strain computation from nodal displacements using the
per-element-type B-matrix formulas in ``element_formulas.py``.

This module contains NO learned parameters — strain is fully determined
by displacement and mesh geometry (see ADR-005 decision #2).

The workflow:
  1. For each element, compute ε = B · u  (per-element constant strain).
  2. Average element strains to nodes (inverse-distance or simple
     averaging).

The result is a per-node strain field in Voigt notation.
"""

from typing import Optional

import numpy as np

from core.mesh import Mesh
from graph_builder.element_formulas import compute_element_strain


def compute_nodal_strain(
    mesh: Mesh,
    displacement: np.ndarray,
    ndim: Optional[int] = None,
) -> np.ndarray:
    """
    Compute per-node strain from nodal displacements via B-matrix.

    For each element, the constant (or centroid-evaluated) strain is
    computed using the element's B-matrix, then the per-element strains
    are averaged to nodes.

    Parameters
    ----------
    mesh : Mesh
        Canonical mesh with coordinates and typed element blocks.
    displacement : np.ndarray
        Nodal displacement field, shape ``(num_nodes, ndim)``.
    ndim : int, optional
        Number of spatial dimensions (2 or 3). If None, inferred from
        the displacement array's second dimension.

    Returns
    -------
    np.ndarray
        Per-node strain in Voigt notation:

        - **2D:** shape ``(num_nodes, 3)`` → ``[εxx, εyy, γxy]``.
        - **3D:** shape ``(num_nodes, 6)`` → ``[εxx, εyy, εzz, γxy, γyz, γxz]``.

    Notes
    -----
    Nodes not belonging to any supported element type will have zero
    strain. The averaging is unweighted (each element contributes
    equally to its nodes).
    """
    num_nodes = mesh.coordinates.shape[0]

    if ndim is None:
        ndim = displacement.shape[1]

    strain_dim = 3 if ndim == 2 else 6

    # Accumulators for nodal averaging
    strain_sum = np.zeros((num_nodes, strain_dim), dtype=np.float64)
    count = np.zeros(num_nodes, dtype=np.int64)

    coords = mesh.coordinates

    for block in mesh.elements:
        element_type = block.element_type
        connectivity = block.connectivity  # (num_elements, nodes_per_element)

        for elem_idx in range(block.num_elements):
            node_ids = connectivity[elem_idx]

            elem_coords = coords[node_ids]      # (npe, ndim_coords)
            elem_disp = displacement[node_ids]   # (npe, ndim_disp)

            # Use only the relevant spatial dimensions for the B-matrix
            if ndim == 2:
                ec = elem_coords[:, :2]
                ed = elem_disp[:, :2]
            else:
                ec = elem_coords[:, :3]
                ed = elem_disp[:, :3]

            try:
                elem_strain = compute_element_strain(element_type, ec, ed)
            except ValueError:
                # Unsupported element type or degenerate element — skip
                continue

            # Accumulate this element's strain to its nodes
            for nid in node_ids:
                strain_sum[nid] += elem_strain
                count[nid] += 1

    # Average: divide accumulated strain by count
    # Nodes with count == 0 keep zero strain (not part of any element)
    nonzero_mask = count > 0
    strain_sum[nonzero_mask] /= count[nonzero_mask, np.newaxis]

    return strain_sum


def compute_element_strains(
    mesh: Mesh,
    displacement: np.ndarray,
    ndim: Optional[int] = None,
) -> np.ndarray:
    """
    Compute per-element strain (one strain vector per element).

    Unlike ``compute_nodal_strain``, this returns element-level strains
    without averaging to nodes. Useful for visualization and validation.

    Parameters
    ----------
    mesh : Mesh
        Canonical mesh.
    displacement : np.ndarray
        Nodal displacement field, shape ``(num_nodes, ndim)``.
    ndim : int, optional
        Number of spatial dimensions. Inferred if not given.

    Returns
    -------
    np.ndarray
        Per-element strain, shape ``(total_elements, strain_dim)``,
        ordered by block, then by element within each block.
    """
    if ndim is None:
        ndim = displacement.shape[1]

    strain_dim = 3 if ndim == 2 else 6
    coords = mesh.coordinates

    element_strains = []

    for block in mesh.elements:
        element_type = block.element_type
        connectivity = block.connectivity

        for elem_idx in range(block.num_elements):
            node_ids = connectivity[elem_idx]
            elem_coords = coords[node_ids]
            elem_disp = displacement[node_ids]

            if ndim == 2:
                ec = elem_coords[:, :2]
                ed = elem_disp[:, :2]
            else:
                ec = elem_coords[:, :3]
                ed = elem_disp[:, :3]

            try:
                elem_strain = compute_element_strain(element_type, ec, ed)
            except ValueError:
                elem_strain = np.zeros(strain_dim, dtype=np.float64)

            element_strains.append(elem_strain)

    if not element_strains:
        return np.empty((0, strain_dim), dtype=np.float64)

    return np.array(element_strains, dtype=np.float64)
