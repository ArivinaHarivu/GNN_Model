"""
Tests for graph_builder.edge_extraction.
"""

import numpy as np
import pytest

from core.element_block import ElementBlock
from graph_builder.edge_extraction import (
    extract_edges,
    extract_edges_per_block,
    get_supported_element_types,
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def single_triangle_block():
    """One triangle with global node indices [0, 1, 2]."""
    return ElementBlock(
        element_type="triangle",
        connectivity=np.array([[0, 1, 2]], dtype=np.int64),
    )


@pytest.fixture
def two_triangle_block():
    """Two triangles sharing edge (1, 2):
       triangle 0: [0, 1, 2]
       triangle 1: [1, 3, 2]
    """
    return ElementBlock(
        element_type="triangle",
        connectivity=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
    )


@pytest.fixture
def single_quad_block():
    """One quad: [0, 1, 2, 3]."""
    return ElementBlock(
        element_type="quad",
        connectivity=np.array([[0, 1, 2, 3]], dtype=np.int64),
    )


@pytest.fixture
def single_tetra_block():
    """One tetrahedron: [0, 1, 2, 3]."""
    return ElementBlock(
        element_type="tetra",
        connectivity=np.array([[0, 1, 2, 3]], dtype=np.int64),
    )


@pytest.fixture
def single_hex_block():
    """One hexahedron: [0, 1, 2, 3, 4, 5, 6, 7]."""
    return ElementBlock(
        element_type="hexahedron",
        connectivity=np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64),
    )


# --------------------------------------------------------------------------
# Tests: extract_edges
# --------------------------------------------------------------------------

class TestExtractEdges:

    def test_single_triangle_produces_6_directed_edges(self, single_triangle_block):
        edge_index = extract_edges([single_triangle_block])
        assert edge_index.shape[0] == 2
        # 3 undirected edges → 6 directed
        assert edge_index.shape[1] == 6

    def test_single_triangle_edges_are_correct(self, single_triangle_block):
        edge_index = extract_edges([single_triangle_block])
        edges = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
        # Should contain both directions of each edge
        assert (0, 1) in edges
        assert (1, 0) in edges
        assert (1, 2) in edges
        assert (2, 1) in edges
        assert (0, 2) in edges
        assert (2, 0) in edges

    def test_shared_edge_is_deduplicated(self, two_triangle_block):
        edge_index = extract_edges([two_triangle_block])
        # Two triangles share edge (1,2).
        # Triangle 0: edges (0,1), (1,2), (0,2) → 3 unique
        # Triangle 1: edges (1,3), (2,3), (1,2) → +2 new (1,2 already seen)
        # Total: 5 undirected → 10 directed
        assert edge_index.shape[1] == 10

    def test_single_quad_produces_8_directed_edges(self, single_quad_block):
        edge_index = extract_edges([single_quad_block])
        # 4 undirected edges → 8 directed
        assert edge_index.shape[1] == 8

    def test_single_tetra_produces_12_directed_edges(self, single_tetra_block):
        edge_index = extract_edges([single_tetra_block])
        # 6 undirected edges → 12 directed
        assert edge_index.shape[1] == 12

    def test_single_hex_produces_24_directed_edges(self, single_hex_block):
        edge_index = extract_edges([single_hex_block])
        # 12 undirected edges → 24 directed
        assert edge_index.shape[1] == 24

    def test_mixed_element_types(self, single_triangle_block, single_quad_block):
        edge_index = extract_edges([single_triangle_block, single_quad_block])
        assert edge_index.shape[0] == 2
        # Triangle: 3 edges + Quad: 4 edges = 7 undirected → 14 directed
        # (assuming no shared edges between the two blocks, which is true
        # here since triangle uses nodes 0,1,2 and quad uses 0,1,2,3 →
        # edges 0-1 and 1-2 are shared → 3+4-2 = 5 → 10)
        # Actually: triangle edges: {(0,1),(1,2),(0,2)}
        # quad edges: {(0,1),(1,2),(2,3),(0,3)}
        # shared: (0,1) and (1,2) → 5 unique → 10 directed
        assert edge_index.shape[1] == 10

    def test_empty_blocks_returns_empty(self):
        edge_index = extract_edges([])
        assert edge_index.shape == (2, 0)

    def test_unsupported_element_type_raises(self):
        block = ElementBlock(
            element_type="unknown_element",
            connectivity=np.array([[0, 1, 2]], dtype=np.int64),
        )
        with pytest.raises(ValueError, match="No edge table"):
            extract_edges([block])

    def test_edge_index_dtype_is_int64(self, single_triangle_block):
        edge_index = extract_edges([single_triangle_block])
        assert edge_index.dtype == np.int64

    def test_bidirectionality(self, single_triangle_block):
        """Every (i, j) edge has a matching (j, i)."""
        edge_index = extract_edges([single_triangle_block])
        forward = set(zip(edge_index[0], edge_index[1]))
        for i, j in forward:
            assert (j, i) in forward


class TestExtractEdgesPerBlock:

    def test_single_triangle_block(self, single_triangle_block):
        edges = extract_edges_per_block(single_triangle_block)
        assert edges.shape == (3, 2)
        # Should be canonical (min, max) ordering
        for row in edges:
            assert row[0] < row[1]


class TestSupportedTypes:

    def test_includes_common_types(self):
        types = get_supported_element_types()
        assert "triangle" in types
        assert "quad" in types
        assert "tetra" in types
        assert "hexahedron" in types
        assert "wedge" in types
        assert "pyramid" in types
