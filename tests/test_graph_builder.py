"""
Tests for graph_builder.graph_builder (Mesh → PyG Data orchestration).
"""

import numpy as np
import pytest

from core.element_block import ElementBlock
from core.mesh import Mesh

# GraphBuilder requires torch + PyG; skip gracefully if not available.
torch = pytest.importorskip("torch")
pyg = pytest.importorskip("torch_geometric")

from graph_builder.graph_builder import GraphBuilder  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def builder():
    return GraphBuilder(dtype="float32")


@pytest.fixture
def simple_triangle_mesh():
    """4 nodes, 2 triangles forming a unit square."""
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
def mesh_with_targets():
    """Mesh with target labels attached."""
    coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    elements = [
        ElementBlock(
            element_type="triangle",
            connectivity=np.array([[0, 1, 2]], dtype=np.int64),
        )
    ]
    targets = {
        "displacement": np.array([[0.01, 0, 0], [0.02, 0, 0], [0, 0, 0]]),
        "von_mises": np.array([1e6, 2e6, 0.5e6]),
    }
    return Mesh(
        coordinates=coords, elements=elements,
        mesh_metadata={"targets": targets},
    )


@pytest.fixture
def mesh_2d():
    """2D mesh — tests coordinate padding."""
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
# Tests
# --------------------------------------------------------------------------

class TestGraphBuilder:

    def test_returns_data_object(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert hasattr(data, "x")
        assert hasattr(data, "edge_index")
        assert hasattr(data, "edge_attr")

    def test_node_feature_shape(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert data.x.shape == (4, 8)  # incl. BFS hop-distance features

    def test_edge_index_shape(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert data.edge_index.shape[0] == 2
        # 5 undirected edges → 10 directed
        assert data.edge_index.shape[1] == 10

    def test_edge_attr_shape(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        # Same number of edges as edge_index columns
        assert data.edge_attr.shape[0] == data.edge_index.shape[1]
        assert data.edge_attr.shape[1] == 4  # dx, dy, dz, length

    def test_global_features_shape(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert data.u.shape == (1, 1)

    def test_pos_attribute(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert data.pos.shape == (4, 3)

    def test_dtype_float32(self, simple_triangle_mesh):
        builder = GraphBuilder(dtype="float32")
        data = builder.build(simple_triangle_mesh)
        assert data.x.dtype == torch.float32
        assert data.edge_attr.dtype == torch.float32

    def test_dtype_float64(self, simple_triangle_mesh):
        builder = GraphBuilder(dtype="float64")
        data = builder.build(simple_triangle_mesh)
        assert data.x.dtype == torch.float64

    def test_edge_index_dtype_long(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert data.edge_index.dtype == torch.long

    def test_2d_mesh_padded_to_3d(self, builder, mesh_2d):
        data = builder.build(mesh_2d)
        assert data.x.shape == (3, 8)  # incl. BFS hop-distance features
        # z-coordinate should be 0
        assert data.x[0, 2].item() == 0.0

    def test_targets_attached(self, builder, mesh_with_targets):
        data = builder.build(mesh_with_targets)
        assert hasattr(data, "y_displacement")
        assert data.y_displacement.shape == (3, 3)
        assert hasattr(data, "y_von_mises")
        assert data.y_von_mises.shape == (3,)

    def test_no_targets_graceful(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert not hasattr(data, "y_displacement")

    def test_metadata_attached(self, builder, simple_triangle_mesh):
        data = builder.build(simple_triangle_mesh)
        assert data.num_element_blocks == 1
        assert data.element_types == ["triangle"]
