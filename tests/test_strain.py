"""
Tests for graph_builder.strain (deterministic strain from displacement).
"""

import numpy as np
import pytest

from core.element_block import ElementBlock
from core.mesh import Mesh
from graph_builder.strain import compute_element_strains, compute_nodal_strain


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def two_triangle_mesh_2d():
    """
    Two-triangle mesh forming a unit square:

        2---3
        |\\  |
        | \\ |
        |  \\|
        0---1

    Triangle 0: (0, 1, 2)
    Triangle 1: (1, 3, 2)
    """
    coords = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])
    elements = [
        ElementBlock(
            element_type="triangle",
            connectivity=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        )
    ]
    return Mesh(coordinates=coords, elements=elements)


@pytest.fixture
def single_tetra_mesh_3d():
    """A single tetrahedron in 3D."""
    coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    elements = [
        ElementBlock(
            element_type="tetra",
            connectivity=np.array([[0, 1, 2, 3]], dtype=np.int64),
        )
    ]
    return Mesh(coordinates=coords, elements=elements)


# --------------------------------------------------------------------------
# Tests: compute_nodal_strain
# --------------------------------------------------------------------------

class TestComputeNodalStrain:

    def test_zero_displacement_gives_zero_strain(self, two_triangle_mesh_2d):
        disp = np.zeros((4, 2))
        strain = compute_nodal_strain(two_triangle_mesh_2d, disp, ndim=2)
        assert strain.shape == (4, 3)
        np.testing.assert_array_almost_equal(strain, 0.0)

    def test_uniform_x_stretch_2d(self, two_triangle_mesh_2d):
        """u = [α·x, 0] → εxx = α everywhere."""
        alpha = 0.01
        coords = two_triangle_mesh_2d.coordinates
        disp = np.column_stack([
            alpha * coords[:, 0],
            np.zeros(4),
        ])
        strain = compute_nodal_strain(two_triangle_mesh_2d, disp, ndim=2)
        # All nodes should have εxx ≈ alpha
        np.testing.assert_array_almost_equal(strain[:, 0], alpha)
        # εyy and γxy should be zero
        np.testing.assert_array_almost_equal(strain[:, 1], 0.0)
        np.testing.assert_array_almost_equal(strain[:, 2], 0.0)

    def test_rigid_translation_gives_zero(self, two_triangle_mesh_2d):
        disp = np.full((4, 2), [5.0, 3.0])
        strain = compute_nodal_strain(two_triangle_mesh_2d, disp, ndim=2)
        np.testing.assert_array_almost_equal(strain, 0.0)

    def test_3d_tetra(self, single_tetra_mesh_3d):
        """Zero displacement → zero strain, shape (4, 6)."""
        disp = np.zeros((4, 3))
        strain = compute_nodal_strain(single_tetra_mesh_3d, disp, ndim=3)
        assert strain.shape == (4, 6)
        np.testing.assert_array_almost_equal(strain, 0.0)

    def test_3d_tetra_x_stretch(self, single_tetra_mesh_3d):
        """u = [α·x, 0, 0] → εxx = α."""
        alpha = 0.02
        coords = single_tetra_mesh_3d.coordinates
        disp = np.column_stack([
            alpha * coords[:, 0],
            np.zeros(4),
            np.zeros(4),
        ])
        strain = compute_nodal_strain(single_tetra_mesh_3d, disp, ndim=3)
        np.testing.assert_array_almost_equal(strain[:, 0], alpha, decimal=10)


# --------------------------------------------------------------------------
# Tests: compute_element_strains
# --------------------------------------------------------------------------

class TestComputeElementStrains:

    def test_shape_2d(self, two_triangle_mesh_2d):
        disp = np.zeros((4, 2))
        strains = compute_element_strains(two_triangle_mesh_2d, disp, ndim=2)
        assert strains.shape == (2, 3)  # 2 elements, 3 strain components

    def test_shape_3d(self, single_tetra_mesh_3d):
        disp = np.zeros((4, 3))
        strains = compute_element_strains(single_tetra_mesh_3d, disp, ndim=3)
        assert strains.shape == (1, 6)  # 1 element, 6 strain components

    def test_zero_displacement(self, two_triangle_mesh_2d):
        disp = np.zeros((4, 2))
        strains = compute_element_strains(two_triangle_mesh_2d, disp, ndim=2)
        np.testing.assert_array_almost_equal(strains, 0.0)

    def test_uniform_stretch_consistent_across_elements(
        self, two_triangle_mesh_2d
    ):
        """Both triangles under the same linear displacement field
        should produce identical strains."""
        alpha = 0.015
        coords = two_triangle_mesh_2d.coordinates
        disp = np.column_stack([alpha * coords[:, 0], np.zeros(4)])
        strains = compute_element_strains(two_triangle_mesh_2d, disp, ndim=2)
        # Both elements should have the same strain
        np.testing.assert_array_almost_equal(strains[0], strains[1])
        np.testing.assert_almost_equal(strains[0, 0], alpha)
