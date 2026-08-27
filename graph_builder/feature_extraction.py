"""
feature_extraction.py

Extracts node, edge, and global feature arrays from a canonical Mesh.

All functions return NumPy arrays. Conversion to torch tensors happens
in ``GraphBuilder``, keeping this module framework-independent per
"Engineering first, AI second."

Node features:
    [x, y, z, is_interior, is_boundary, is_load,
     hops_to_nearest_loaded_node, hops_to_nearest_fixed_node]
    — shape (N, 8)

    The two hop-distance features encode how far (in graph hops) each
    node is from the nearest load application point and the nearest
    fixed (Dirichlet BC) node. They give the model global structural
    context even when message passing cannot propagate far enough to
    reach all nodes from the boundary — see the global-broadcast ADR.

Edge features:
    [dx, dy, dz, length]  — shape (E, 4)

Global features:
    [total_load_magnitude]  — shape (1,)
"""

from collections import deque
from typing import Optional

import numpy as np

from core.mesh import Mesh


# --------------------------------------------------------------------------
# Node type encoding — multi-hot columns
# --------------------------------------------------------------------------

# Column indices for the multi-hot node-type array
NODE_FLAG_INTERIOR = 0
NODE_FLAG_BOUNDARY = 1
NODE_FLAG_LOAD = 2
NUM_NODE_FLAGS = 3


def extract_node_features(mesh: Mesh, edge_index: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Build the node feature matrix from mesh coordinates and metadata.

    Parameters
    ----------
    mesh : Mesh
        Canonical mesh with coordinates and optional boundary_conditions /
        loads arrays.
    edge_index : np.ndarray, optional
        Directed edge index of shape ``(2, num_edges)``, used to compute
        BFS-based hop-distance features. If None, hop features are filled
        with zeros (degenerate — avoid in training).

    Returns
    -------
    np.ndarray
        Node features of shape ``(num_nodes, 8)``:
        columns [x, y, z, is_interior, is_boundary, is_load,
        hops_to_nearest_loaded, hops_to_nearest_fixed].
        2D meshes are zero-padded to 3D (z = 0).
    """
    coords = _pad_to_3d(mesh.coordinates)
    num_nodes = coords.shape[0]

    type_flags = _compute_node_type_flags(
        num_nodes, mesh.boundary_conditions, mesh.loads
    )

    if edge_index is not None:
        bc_mask = type_flags[:, 1].astype(bool)   # is_boundary column
        load_mask = type_flags[:, 2].astype(bool)  # is_load column
        hop_features = compute_hop_features(
            num_nodes, edge_index, bc_mask, load_mask
        )
    else:
        hop_features = np.zeros((num_nodes, 2), dtype=np.float32)

    return np.hstack([coords, type_flags, hop_features])


def extract_edge_features(
    coordinates: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    """
    Compute edge features from node coordinates and edge connectivity.

    Parameters
    ----------
    coordinates : np.ndarray
        Node positions, shape ``(num_nodes, 3)`` (already 3D-padded).
    edge_index : np.ndarray
        Directed edge index, shape ``(2, num_edges)`` — PyG convention.

    Returns
    -------
    np.ndarray
        Edge features of shape ``(num_edges, 4)``:
        columns [dx, dy, dz, length], where (dx, dy, dz) is the
        relative position vector from sender to receiver.
    """
    senders = edge_index[0]
    receivers = edge_index[1]

    sender_pos = coordinates[senders]    # (E, 3)
    receiver_pos = coordinates[receivers]  # (E, 3)

    relative_pos = receiver_pos - sender_pos  # (E, 3)
    lengths = np.linalg.norm(relative_pos, axis=1, keepdims=True)  # (E, 1)

    return np.hstack([relative_pos, lengths])


def extract_global_features(mesh: Mesh) -> np.ndarray:
    """
    Compute the graph-level global feature vector.

    Currently contains a single scalar: the total applied load magnitude.
    Extensible — future versions may add pinned-node count, gravity, etc.

    Parameters
    ----------
    mesh : Mesh
        Canonical mesh with optional loads array.

    Returns
    -------
    np.ndarray
        Global feature vector of shape ``(1,)``.
    """
    if mesh.loads is not None and mesh.loads.size > 0:
        # Total load magnitude: sum of the L2 norms of each individual load vector
        total_load = np.linalg.norm(mesh.loads, axis=1).sum()
    elif mesh.mesh_metadata.get("total_load_magnitude") is not None:
        # Fallback for datasets (e.g. SFEM .h5) that record only a scalar
        # magnitude rather than per-node load vectors.
        total_load = float(mesh.mesh_metadata["total_load_magnitude"])
    else:
        total_load = 0.0

    return np.array([total_load], dtype=np.float64)


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------


def _pad_to_3d(coordinates: np.ndarray) -> np.ndarray:
    """
    Ensure coordinates are 3D. Pads 2D (N, 2) arrays with z = 0.

    Parameters
    ----------
    coordinates : np.ndarray
        Shape ``(N, 2)`` or ``(N, 3)``.

    Returns
    -------
    np.ndarray
        Shape ``(N, 3)``.
    """
    if coordinates.shape[1] == 3:
        return coordinates.copy()

    if coordinates.shape[1] == 2:
        num_nodes = coordinates.shape[0]
        return np.hstack([
            coordinates,
            np.zeros((num_nodes, 1), dtype=coordinates.dtype),
        ])

    raise ValueError(
        f"Coordinates must be 2D or 3D, got shape {coordinates.shape}"
    )


def _compute_node_type_flags(
    num_nodes: int,
    boundary_conditions: Optional[np.ndarray],
    loads: Optional[np.ndarray],
) -> np.ndarray:
    """
    Build a multi-hot node-type matrix.

    Unlike the previous ``_classify_node_types`` which forced each node
    into a single mutually-exclusive category (silently dropping boundary
    info when a load was also present), this function preserves all
    independent physical properties.

    Parameters
    ----------
    num_nodes : int
        Total number of nodes.
    boundary_conditions : Optional[np.ndarray]
        Per-node boundary condition flags. Non-zero values mark a node
        as constrained (boundary). Can be:
        - shape ``(num_nodes,)`` — scalar flag per node, or
        - shape ``(num_nodes, ndim)`` — per-DOF flags (any non-zero → boundary).
        None means no boundary information available.
    loads : Optional[np.ndarray]
        Per-node load vectors, shape ``(num_nodes, ndim)``. Nodes with
        a non-zero load vector are marked as load nodes. None means no
        loads.

    Returns
    -------
    np.ndarray
        Multi-hot matrix of shape ``(num_nodes, 3)`` with columns
        ``[is_interior, is_boundary, is_load]``, dtype int64.
        A node can have multiple flags set simultaneously
        (e.g. ``[0, 1, 1]`` for a boundary node that also carries a load).
    """
    # --- boundary mask ---
    if boundary_conditions is not None:
        bc = np.asarray(boundary_conditions)
        if bc.ndim == 2:
            bc_mask = np.any(bc != 0, axis=1)
        else:
            bc_mask = bc != 0
    else:
        bc_mask = np.zeros(num_nodes, dtype=bool)

    # --- load mask ---
    if loads is not None:
        load_arr = np.asarray(loads)
        if load_arr.ndim == 2:
            load_mask = np.any(load_arr != 0, axis=1)
        else:
            load_mask = load_arr != 0
    else:
        load_mask = np.zeros(num_nodes, dtype=bool)

    # --- interior = not on the boundary ---
    interior_mask = ~bc_mask

    return np.column_stack([
        interior_mask,
        bc_mask,
        load_mask,
    ]).astype(np.int64)


# --------------------------------------------------------------------------
# Hop-distance features (BFS from source nodes)
# --------------------------------------------------------------------------

_HOP_CAP = 20
"""Cap applied to hop distances before normalisation.

Set to ``num_processor_layers + margin`` (15 + 5 = 20). Nodes farther
than this cap from any source receive a normalised value of 1.0,
indicating they are fully outside the message-passing receptive field.
"""


def compute_hop_features(
    num_nodes: int,
    edge_index: np.ndarray,
    bc_mask: np.ndarray,
    load_mask: np.ndarray,
    hop_cap: int = _HOP_CAP,
) -> np.ndarray:
    """
    Compute normalised BFS hop-distance features from BC and load nodes.

    Runs two multi-source BFS passes on the undirected graph implied by
    ``edge_index`` — one from all fixed (Dirichlet BC) nodes, one from
    all load-application nodes — and returns the resulting distances
    normalised to ``[0, 1]`` by ``hop_cap``.

    Parameters
    ----------
    num_nodes : int
        Total node count.
    edge_index : np.ndarray
        Directed edge index, shape ``(2, num_edges)``.
    bc_mask : np.ndarray
        Boolean array of shape ``(num_nodes,)``, True for fixed nodes.
    load_mask : np.ndarray
        Boolean array of shape ``(num_nodes,)``, True for load nodes.
    hop_cap : int, optional
        Distance values are clamped to this maximum before normalisation.
        Default is ``_HOP_CAP`` (20).

    Returns
    -------
    np.ndarray
        Shape ``(num_nodes, 2)``, dtype float32.
        Column 0: normalised hops to nearest fixed node.
        Column 1: normalised hops to nearest loaded node.
        Unreachable nodes receive a value of 1.0 (== hop_cap / hop_cap).
    """
    # Build undirected adjacency list from directed edge_index
    src, dst = edge_index[0], edge_index[1]
    adj: list = [[] for _ in range(num_nodes)]
    for u, v in zip(src.tolist(), dst.tolist()):
        adj[u].append(v)
        adj[v].append(u)  # edge_index is already bidirectional, but dedup is harmless

    hops_to_bc = _bfs_from_sources(num_nodes, adj, bc_mask)
    hops_to_load = _bfs_from_sources(num_nodes, adj, load_mask)

    # Clamp and normalise to [0, 1]
    hops_bc_norm = np.clip(hops_to_bc, 0, hop_cap).astype(np.float32) / hop_cap
    hops_load_norm = np.clip(hops_to_load, 0, hop_cap).astype(np.float32) / hop_cap

    return np.column_stack([hops_bc_norm, hops_load_norm])


def _bfs_from_sources(
    num_nodes: int,
    adj: list,
    source_mask: np.ndarray,
) -> np.ndarray:
    """
    Multi-source BFS returning the shortest hop distance from any source.

    Parameters
    ----------
    num_nodes : int
        Total number of nodes.
    adj : list of list
        Adjacency list (undirected), length ``num_nodes``.
    source_mask : np.ndarray
        Boolean array of shape ``(num_nodes,)``. True marks source nodes
        (distance 0).

    Returns
    -------
    np.ndarray
        Integer distances, shape ``(num_nodes,)``.
        Unreachable nodes have distance ``num_nodes`` (serves as infinity).
    """
    INF = num_nodes  # sentinel for unreachable
    dist = np.full(num_nodes, INF, dtype=np.int32)
    queue: deque = deque()

    for node in np.where(source_mask)[0]:
        dist[node] = 0
        queue.append(node)

    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if dist[v] == INF:
                dist[v] = dist[u] + 1
                queue.append(v)

    return dist
