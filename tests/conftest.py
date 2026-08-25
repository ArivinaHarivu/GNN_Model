"""
Shared fixtures for mesh_loader / validators tests.
"""

import numpy as np
import meshio
import pytest


@pytest.fixture
def triangle_points():
    """4 nodes forming a 2-triangle unit square, plus 2 extra nodes for
    a mixed-type mesh fixture."""
    return np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
    ])


@pytest.fixture
def single_type_meshio_mesh(triangle_points):
    """A simple single-element-type (triangle) meshio.Mesh."""
    cells = [("triangle", np.array([[0, 1, 2], [1, 3, 2]]))]
    return meshio.Mesh(triangle_points, cells)


@pytest.fixture
def mixed_type_meshio_mesh(triangle_points):
    """A meshio.Mesh mixing triangle and quad element types."""
    cells = [
        ("triangle", np.array([[0, 1, 2]])),
        ("quad", np.array([[1, 4, 5, 3]])),
    ]
    return meshio.Mesh(triangle_points, cells)


@pytest.fixture
def meshio_mesh_with_vertex_tags(triangle_points):
    """A meshio.Mesh with an auxiliary vertex block that should be
    excluded from the converted Mesh's elements."""
    cells = [
        ("triangle", np.array([[0, 1, 2], [1, 3, 2]])),
        ("vertex", np.array([[0], [1]])),
    ]
    return meshio.Mesh(triangle_points, cells)


@pytest.fixture
def meshio_mesh_with_gmsh_physical(triangle_points):
    """A meshio.Mesh with Gmsh-style material tags."""
    cells = [("triangle", np.array([[0, 1, 2], [1, 3, 2]]))]
    return meshio.Mesh(
        triangle_points, cells,
        cell_data={"gmsh:physical": [np.array([7, 7])]},
    )


@pytest.fixture
def meshio_mesh_with_cell_sets(triangle_points):
    """A meshio.Mesh with Abaqus-style material assignment via named
    cell sets instead of gmsh:physical."""
    cells = [("triangle", np.array([[0, 1, 2], [1, 3, 2]]))]
    cell_sets = {
        "STEEL": [np.array([0])],
        "ALUMINUM": [np.array([1])],
    }
    return meshio.Mesh(triangle_points, cells, cell_sets=cell_sets)
