"""
Tests for graph_builder.feature_extraction.
"""

import numpy as np
import pytest

from core.element_block import ElementBlock
from core.mesh import Mesh
from graph_builder.feature_extraction import (
    NODE_FLAG_BOUNDARY,
    NODE_FLAG_INTERIOR,
    NODE_FLAG_LOAD,
    NUM_NODE_FLAGS,
    extract_edge_features,
    extract_global_features,
    extract_node_features,
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def simple_mesh_3d():
    """A 4-node, 2-triangle mesh in 3D with no BCs or loads."""
    coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    elements = [
        ElementBlock(
            element_type="triangle",
            connectivity=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        )
    ]
    return Mesh(coordinates=coords, elements=elements)


@pytest.fixture
def mesh_with_bcs_and_loads():
    """A mesh where node 0 is fixed, node 3 has a load."""
    coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    elements = [
        ElementBlock(
            element_type="triangle",
            connectivity=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        )
    ]
    # Node 0 is fixed in all directions
    bcs = np.array([
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ])
    # Node 3 has a load
    loads = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, -100.0, 0.0],
    ])
    return Mesh(
        coordinates=coords, elements=elements,
        boundary_conditions=bcs, loads=loads,
    )


@pytest.fixture
def mesh_2d():
    """A 2D mesh (coordinates have only x, y)."""
    coords = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, 1.0],
    ])
    elements = [
        ElementBlock(
            element_type="triangle",
            connectivity=np.array([[0, 1, 2]], dtype=np.int64),
        )
    ]
    return Mesh(coordinates=coords, elements=elements)


# --------------------------------------------------------------------------
# Tests: extract_node_features
# --------------------------------------------------------------------------

class TestExtractNodeFeatures:

    def test_shape_3d_mesh(self, simple_mesh_3d):
        features = extract_node_features(simple_mesh_3d)
        assert features.shape == (4, 8)  # 4 nodes, 8 features (incl. BFS hop-distance features)

    def test_shape_2d_mesh(self, mesh_2d):
        features = extract_node_features(mesh_2d)
        assert features.shape == (3, 8)  # 3 nodes, 8 features (z padded, incl. BFS hop-distance features)

    def test_coordinates_in_first_three_cols(self, simple_mesh_3d):
        features = extract_node_features(simple_mesh_3d)
        np.testing.assert_array_almost_equal(
            features[:, :3], simple_mesh_3d.coordinates
        )

    def test_2d_coordinates_padded_with_zero_z(self, mesh_2d):
        features = extract_node_features(mesh_2d)
        np.testing.assert_array_almost_equal(features[:, 2], 0.0)

    def test_all_interior_when_no_bcs_loads(self, simple_mesh_3d):
        features = extract_node_features(simple_mesh_3d)
        # Multi-hot: [1, 0, 0] for interior-only nodes
        np.testing.assert_array_equal(features[:, 3], 1.0)  # is_interior
        np.testing.assert_array_equal(features[:, 4], 0.0)  # is_boundary
        np.testing.assert_array_equal(features[:, 5], 0.0)  # is_load

    def test_boundary_and_load_classification(self, mesh_with_bcs_and_loads):
        features = extract_node_features(mesh_with_bcs_and_loads)
        # Node 0: boundary only → [0, 1, 0]
        assert features[0, 3] == 0.0  # not interior
        assert features[0, 4] == 1.0  # is boundary
        assert features[0, 5] == 0.0  # not load

        # Node 3: interior + load → [1, 0, 1]
        assert features[3, 3] == 1.0  # is interior (no BC)
        assert features[3, 4] == 0.0  # not boundary
        assert features[3, 5] == 1.0  # is load

        # Nodes 1, 2: interior only → [1, 0, 0]
        for i in [1, 2]:
            assert features[i, 3] == 1.0
            assert features[i, 4] == 0.0
            assert features[i, 5] == 0.0

    def test_boundary_and_load_overlap(self):
        """A node with both a BC and a load should get [0, 1, 1]."""
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        elements = [
            ElementBlock(
                element_type="triangle",
                connectivity=np.array([[0, 1, 0]], dtype=np.int64),
            )
        ]
        bcs = np.array([[1, 1, 1], [0, 0, 0]])     # node 0 fixed
        loads = np.array([[0.0, -50.0, 0.0], [0.0, 0.0, 0.0]])  # node 0 loaded
        mesh = Mesh(
            coordinates=coords, elements=elements,
            boundary_conditions=bcs, loads=loads,
        )
        features = extract_node_features(mesh)
        # Node 0: boundary AND load → [0, 1, 1]
        assert features[0, 3] == 0.0  # not interior
        assert features[0, 4] == 1.0  # is boundary
        assert features[0, 5] == 1.0  # is load
        # Node 1: interior only → [1, 0, 0]
        assert features[1, 3] == 1.0
        assert features[1, 4] == 0.0
        assert features[1, 5] == 0.0


# --------------------------------------------------------------------------
# Tests: extract_edge_features
# --------------------------------------------------------------------------

class TestExtractEdgeFeatures:

    def test_shape(self):
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        # Two directed edges: 0→1 and 1→0
        edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64)
        features = extract_edge_features(coords, edge_index)
        assert features.shape == (2, 4)  # 2 edges, 4 features

    def test_relative_position(self):
        coords = np.array([
            [0.0, 0.0, 0.0],
            [3.0, 4.0, 0.0],
        ])
        edge_index = np.array([[0], [1]], dtype=np.int64)
        features = extract_edge_features(coords, edge_index)
        np.testing.assert_array_almost_equal(features[0, :3], [3.0, 4.0, 0.0])

    def test_edge_length(self):
        coords = np.array([
            [0.0, 0.0, 0.0],
            [3.0, 4.0, 0.0],
        ])
        edge_index = np.array([[0], [1]], dtype=np.int64)
        features = extract_edge_features(coords, edge_index)
        np.testing.assert_almost_equal(features[0, 3], 5.0)

    def test_reverse_edge_has_negated_direction(self):
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64)
        features = extract_edge_features(coords, edge_index)
        # Forward: [1, 0, 0], Reverse: [-1, 0, 0]
        np.testing.assert_array_almost_equal(features[0, :3], [1, 0, 0])
        np.testing.assert_array_almost_equal(features[1, :3], [-1, 0, 0])
        # Both lengths should be 1.0
        np.testing.assert_almost_equal(features[0, 3], 1.0)
        np.testing.assert_almost_equal(features[1, 3], 1.0)


# --------------------------------------------------------------------------
# Tests: extract_global_features
# --------------------------------------------------------------------------

class TestExtractGlobalFeatures:

    def test_no_loads_returns_zero(self, simple_mesh_3d):
        features = extract_global_features(simple_mesh_3d)
        assert features.shape == (1,)
        assert features[0] == 0.0

    def test_with_loads(self, mesh_with_bcs_and_loads):
        features = extract_global_features(mesh_with_bcs_and_loads)
        assert features.shape == (1,)
        # Total load: [0, -100, 0] → magnitude = 100.0
        np.testing.assert_almost_equal(features[0], 100.0)

    def test_multiple_loads_sum(self):
        coords = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float64)
        elements = [
            ElementBlock(
                element_type="triangle",
                connectivity=np.array([[0, 1, 0]], dtype=np.int64),
            )
        ]
        loads = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
        mesh = Mesh(coordinates=coords, elements=elements, loads=loads)
        features = extract_global_features(mesh)
        # Sum of individual load magnitudes: 10 + 10 = 20.0
        expected = 20.0
        np.testing.assert_almost_equal(features[0], expected)
