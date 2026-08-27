"""
graph_builder.py

Converts a canonical Mesh into a PyTorch Geometric ``Data`` object
with proper node, edge, and global features — ready for the GNN.

This is the single conversion point between the engineering domain
(Mesh, ElementBlocks, NumPy) and the ML domain (PyG Data, torch
tensors). Everything upstream of this is NumPy-only; everything
downstream is PyTorch.

See ARCHITECTURE.md: Mesh → Validation → **Graph Builder** → GNN.
"""

from typing import Optional

import numpy as np

from core.mesh import Mesh
from graph_builder.edge_extraction import extract_edges
from graph_builder.feature_extraction import (
    extract_edge_features,
    extract_global_features,
    extract_node_features,
)

# Lazy import of torch / PyG so that the rest of the graph_builder
# package (edge_extraction, feature_extraction, element_formulas,
# strain) stays usable without PyTorch installed.
_TORCH_AVAILABLE = False
try:
    import torch
    from graph_builder.mesh_data import MeshData
    _TORCH_AVAILABLE = True
except ImportError:
    pass


class GraphBuilder:
    """
    Converts a canonical ``Mesh`` into a PyTorch Geometric ``Data`` object.

    The resulting graph has:

    - **Node features** (``data.x``): [x, y, z, is_interior, is_boundary,
      is_load, hops_to_nearest_fixed, hops_to_nearest_loaded] —
      shape ``(N, 8)``.
    - **Edge index** (``data.edge_index``): bidirectional, deduplicated
      edges — shape ``(2, E)``.
    - **Edge features** (``data.edge_attr``): [dx, dy, dz, length] —
      shape ``(E, 4)``.
    - **Global features** (``data.u``): [total_load_magnitude] —
      shape ``(1, 1)``.
    - **Element connectivity** (``data.elem_conn``): shape ``(E_elem, 10)``
      for tet10 (quadratic tetrahedral) meshes. Node indices are
      auto-incremented by the PyG DataLoader when batching
      (see ``MeshData.__inc__``).
    - **Targets** (optional): ``data.y_displacement``,
      ``data.y_stress``, etc. — from ``mesh.mesh_metadata["targets"]``.

    Parameters
    ----------
    dtype : str, optional
        Torch dtype for float tensors: ``"float32"`` (default, faster
        training) or ``"float64"`` (higher precision). Index tensors
        are always ``torch.long``.
    """

    def __init__(self, dtype: str = "float32"):
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "GraphBuilder requires PyTorch and PyTorch Geometric. "
                "Install them with: pip install torch torch_geometric"
            )
        self._dtype = getattr(torch, dtype)

    def build(self, mesh: Mesh) -> "Data":
        """
        Convert a validated Mesh into a PyG Data object.

        Parameters
        ----------
        mesh : Mesh
            Canonical mesh (should have passed validation).

        Returns
        -------
        torch_geometric.data.Data
            Graph representation with node/edge/global features.
        """
        # ----- Edge index (NumPy → torch) -----
        edge_index_np = extract_edges(mesh.elements)
        edge_index = torch.as_tensor(edge_index_np, dtype=torch.long)

        # ----- Node features (includes BFS hop distances) -----
        node_features_np = extract_node_features(mesh, edge_index_np)
        x = torch.as_tensor(node_features_np, dtype=self._dtype)

        # ----- Edge features -----
        coords_3d = node_features_np[:, :3]  # first 3 cols are x,y,z
        edge_features_np = extract_edge_features(coords_3d, edge_index_np)
        edge_attr = torch.as_tensor(edge_features_np, dtype=self._dtype)

        # ----- Global features -----
        global_features_np = extract_global_features(mesh)
        # Shape (1, num_global_features) — batch dimension for PyG
        u = torch.as_tensor(
            global_features_np.reshape(1, -1), dtype=self._dtype
        )

        # ----- Element connectivity (for vectorised B-matrix strain) -----
        # Concatenate connectivity from all element blocks.
        # For the synthetic dataset this is exclusively tetra10 (10 nodes/elem).
        # Mixed-type meshes (e.g. hex + tetra10) are not yet supported here;
        # they will raise a shape mismatch when stacked — add a filter if
        # needed in future.
        elem_conn_list = [
            block.connectivity for block in mesh.elements
            if block.connectivity.shape[1] == 10  # tetra10 only
        ]
        if elem_conn_list:
            elem_conn_np = np.concatenate(elem_conn_list, axis=0)  # (E_elem, 10)
            elem_conn = torch.as_tensor(elem_conn_np, dtype=torch.long)
        else:
            elem_conn = torch.zeros((0, 10), dtype=torch.long)

        # ----- Construct MeshData object -----
        data = MeshData(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            u=u,
            elem_conn=elem_conn,
        )

        # ----- Attach mesh metadata for traceability -----
        data.num_element_blocks = len(mesh.elements)
        data.element_types = [b.element_type for b in mesh.elements]

        # ----- Attach target labels if present -----
        self._attach_targets(data, mesh)

        # ----- Attach raw coordinates separately (for strain computation) -----
        data.pos = torch.as_tensor(coords_3d, dtype=self._dtype)

        return data

    def _attach_targets(self, data: "Data", mesh: Mesh) -> None:
        """
        If the mesh carries ground-truth target arrays in its metadata,
        attach them to the Data object as named attributes.

        Expected metadata structure::

            mesh.mesh_metadata["targets"] = {
                "displacement": np.ndarray,  # (N, ndim)
                "stress": np.ndarray,        # (N, 6) or (N, 3)
                "strain": np.ndarray,        # (N, 6) or (N, 3)
                "von_mises": np.ndarray,     # (N,) or (N, 1)
                "safety_factor": np.ndarray, # (N,) or (N, 1)
            }

        All are optional. Present keys become ``data.y_<key>`` tensors.
        """
        targets = mesh.mesh_metadata.get("targets")
        if targets is None:
            return

        _TARGET_KEYS = [
            "displacement",
            "reaction_force",
            "stress",
            "strain",
            "von_mises",
            "safety_factor",
        ]

        for key in _TARGET_KEYS:
            arr = targets.get(key)
            if arr is not None:
                tensor = torch.as_tensor(arr, dtype=self._dtype)
                setattr(data, f"y_{key}", tensor)
