"""
edge_extraction.py

Extracts edges from mesh element connectivity, producing a deduplicated,
bidirectional edge index array suitable for graph neural networks.

Each element type has a local edge table mapping local node index pairs
that form an edge. For example, a triangle with local nodes (0, 1, 2)
has edges (0,1), (1,2), (2,0). The edge table is used to translate each
element's connectivity into global node-pair edges.

Edges are deduplicated (shared faces between elements produce only one
edge) and then made bidirectional (each undirected edge becomes two
directed edges: i→j and j→i), matching PyTorch Geometric's convention.

This module is NumPy-only -- no PyTorch dependency.
See ADR-004 for why edges are extracted per element type.
"""

from typing import Dict, List, Tuple

import numpy as np

from core.element_block import ElementBlock


# --------------------------------------------------------------------------
# Local edge tables: for each element type, the list of (local_i, local_j)
# pairs that form an edge within one element. Only one direction is listed;
# the bidirectional expansion happens at the end.
#
# Node orderings follow meshio/VTK conventions.
# --------------------------------------------------------------------------

_EDGE_TABLES: Dict[str, List[Tuple[int, int]]] = {
    # -- 2D shell elements --
    "triangle": [
        (0, 1), (1, 2), (2, 0),
    ],
    "triangle6": [
        (0, 1), (1, 2), (2, 0),
        (0, 3), (3, 1),  # mid-edge node 3 on edge 0-1
        (1, 4), (4, 2),  # mid-edge node 4 on edge 1-2
        (2, 5), (5, 0),  # mid-edge node 5 on edge 2-0
    ],
    "quad": [
        (0, 1), (1, 2), (2, 3), (3, 0),
    ],
    "quad8": [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (0, 4), (4, 1),
        (1, 5), (5, 2),
        (2, 6), (6, 3),
        (3, 7), (7, 0),
    ],
    "quad9": [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (0, 4), (4, 1),
        (1, 5), (5, 2),
        (2, 6), (6, 3),
        (3, 7), (7, 0),
        (4, 8), (5, 8), (6, 8), (7, 8),  # center node 8
    ],
    # -- 3D volumetric elements --
    "tetra": [
        (0, 1), (0, 2), (0, 3),
        (1, 2), (1, 3),
        (2, 3),
    ],
    "tetra10": [
        (0, 1), (0, 2), (0, 3),
        (1, 2), (1, 3), (2, 3),
        (0, 4), (4, 1),
        (1, 5), (5, 2),
        (0, 6), (6, 2),
        (0, 7), (7, 3),
        (1, 8), (8, 3),
        (2, 9), (9, 3),
    ],
    "hexahedron": [
        # Bottom face edges
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Top face edges
        (4, 5), (5, 6), (6, 7), (7, 4),
        # Vertical edges
        (0, 4), (1, 5), (2, 6), (3, 7),
    ],
    "wedge": [
        # Bottom triangle
        (0, 1), (1, 2), (2, 0),
        # Top triangle
        (3, 4), (4, 5), (5, 3),
        # Vertical edges
        (0, 3), (1, 4), (2, 5),
    ],
    "pyramid": [
        # Base quad
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Apex edges
        (0, 4), (1, 4), (2, 4), (3, 4),
    ],
}


def get_supported_element_types() -> List[str]:
    """Return the list of element types with known edge tables."""
    return list(_EDGE_TABLES.keys())


def extract_edges(element_blocks: List[ElementBlock]) -> np.ndarray:
    """
    Extract a deduplicated, bidirectional edge index from element blocks.

    Parameters
    ----------
    element_blocks : List[ElementBlock]
        One or more typed element blocks, as stored in ``Mesh.elements``.

    Returns
    -------
    np.ndarray
        Edge index array of shape ``(2, num_edges)``, where each column
        ``[i, j]`` is a directed edge from node ``i`` to node ``j``.
        Every undirected mesh edge appears twice (i→j and j→i).

    Raises
    ------
    ValueError
        If an element block has an unrecognized element type with no
        entry in the edge table.
    """
    edge_set: set = set()

    for block in element_blocks:
        edge_table = _get_edge_table(block.element_type)
        connectivity = block.connectivity  # (num_elements, nodes_per_element)

        for local_i, local_j in edge_table:
            # Vectorised: extract global node pairs for all elements at once
            global_i = connectivity[:, local_i]
            global_j = connectivity[:, local_j]

            for gi, gj in zip(global_i, global_j):
                # Canonical ordering for deduplication (smaller index first)
                edge_set.add((min(gi, gj), max(gi, gj)))

    if not edge_set:
        return np.empty((2, 0), dtype=np.int64)

    # Convert to sorted array for deterministic ordering
    undirected = np.array(sorted(edge_set), dtype=np.int64)  # (E, 2)

    # Make bidirectional: each (i, j) becomes (i, j) and (j, i)
    bidirectional = np.concatenate([undirected, undirected[:, ::-1]], axis=0)

    # Transpose to PyG convention: (2, 2*E)
    return bidirectional.T


def extract_edges_per_block(block: ElementBlock) -> np.ndarray:
    """
    Extract edges from a single element block (for per-block processing).

    Parameters
    ----------
    block : ElementBlock
        A single typed element block.

    Returns
    -------
    np.ndarray
        Undirected, deduplicated edge array of shape ``(num_edges, 2)``.
        Each row is a canonical ``(min_node, max_node)`` pair.
    """
    edge_table = _get_edge_table(block.element_type)
    edge_set: set = set()

    connectivity = block.connectivity

    for local_i, local_j in edge_table:
        global_i = connectivity[:, local_i]
        global_j = connectivity[:, local_j]

        for gi, gj in zip(global_i, global_j):
            edge_set.add((min(gi, gj), max(gi, gj)))

    if not edge_set:
        return np.empty((0, 2), dtype=np.int64)

    return np.array(sorted(edge_set), dtype=np.int64)


def _get_edge_table(element_type: str) -> List[Tuple[int, int]]:
    """
    Look up the local edge table for a given element type.

    Raises
    ------
    ValueError
        If the element type has no registered edge table.
    """
    # Handle higher-order variants that share the same base edge topology
    # but add mid-edge nodes (already handled in the table for common ones).
    table = _EDGE_TABLES.get(element_type)
    if table is None:
        # Try stripping higher-order suffixes
        base_type = _strip_higher_order_suffix(element_type)
        table = _EDGE_TABLES.get(base_type)

    if table is None:
        raise ValueError(
            f"No edge table registered for element type '{element_type}'. "
            f"Supported types: {sorted(_EDGE_TABLES.keys())}"
        )
    return table


def _strip_higher_order_suffix(element_type: str) -> str:
    """
    Strip numeric suffixes from higher-order element type names.

    E.g. 'hexahedron20' → 'hexahedron', 'wedge15' → 'wedge'.
    Only returns the base name if it exists in the edge table.
    """
    base = element_type.rstrip("0123456789")
    return base if base in _EDGE_TABLES else element_type
