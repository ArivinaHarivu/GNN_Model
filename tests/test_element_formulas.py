"""
Tests for graph_builder.element_formulas (B-matrix computation).
"""

import numpy as np
import pytest

from graph_builder.element_formulas import (
    compute_b_matrix,
    compute_element_strain,
    get_supported_element_types,
)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def unit_right_triangle():
    """Unit right triangle in 2D: (0,0), (1,0), (0,1). Area = 0.5."""
    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ])


@pytest.fixture
def unit_square_quad():
    """Unit square quad in 2D: (0,0), (1,0), (1,1), (0,1)."""
    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ])


@pytest.fixture
def unit_tetrahedron():
    """Reference tetrahedron: (0,0,0), (1,0,0), (0,1,0), (0,0,1).
    Volume = 1/6."""
    return np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])


@pytest.fixture
def unit_cube_hex():
    """Unit cube hexahedron: corners at (0,0,0) to (1,1,1)."""
    return np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ])


# --------------------------------------------------------------------------
# Tests: B-matrix shapes
# --------------------------------------------------------------------------

class TestBMatrixShapes:

    def test_triangle_shape(self, unit_right_triangle):
        B = compute_b_matrix("triangle", unit_right_triangle)
        assert B.shape == (3, 6)

    def test_quad_shape(self, unit_square_quad):
        B = compute_b_matrix("quad", unit_square_quad)
        assert B.shape == (3, 8)

    def test_tetra_shape(self, unit_tetrahedron):
        B = compute_b_matrix("tetra", unit_tetrahedron)
        assert B.shape == (6, 12)

    def test_hex_shape(self, unit_cube_hex):
        B = compute_b_matrix("hexahedron", unit_cube_hex)
        assert B.shape == (6, 24)


# --------------------------------------------------------------------------
# Tests: Triangle B-matrix correctness
# --------------------------------------------------------------------------

class TestTriangleBMatrix:

    def test_uniform_x_stretch_gives_exx(self, unit_right_triangle):
        """Pure x-stretch: u = [αx, 0], so εxx = α, εyy = 0, γxy = 0."""
        alpha = 0.01
        disp = np.array([
            [0.0, 0.0],
            [alpha, 0.0],
            [0.0, 0.0],
        ])
        strain = compute_element_strain("triangle", unit_right_triangle, disp)
        np.testing.assert_almost_equal(strain[0], alpha)   # εxx
        np.testing.assert_almost_equal(strain[1], 0.0)     # εyy
        np.testing.assert_almost_equal(strain[2], 0.0)     # γxy

    def test_uniform_y_stretch_gives_eyy(self, unit_right_triangle):
        """Pure y-stretch: u = [0, βy], so εyy = β."""
        beta = 0.02
        disp = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, beta],
        ])
        strain = compute_element_strain("triangle", unit_right_triangle, disp)
        np.testing.assert_almost_equal(strain[0], 0.0)     # εxx
        np.testing.assert_almost_equal(strain[1], beta)    # εyy
        np.testing.assert_almost_equal(strain[2], 0.0)     # γxy

    def test_pure_shear(self, unit_right_triangle):
        """Simple shear: u = [γy, 0], so γxy = γ."""
        gamma = 0.005
        disp = np.array([
            [0.0, 0.0],          # at (0,0): u = [0, 0]
            [0.0, 0.0],          # at (1,0): u = [0, 0]
            [gamma, 0.0],        # at (0,1): u = [γ·1, 0]
        ])
        strain = compute_element_strain("triangle", unit_right_triangle, disp)
        np.testing.assert_almost_equal(strain[0], 0.0)     # εxx
        np.testing.assert_almost_equal(strain[1], 0.0)     # εyy
        np.testing.assert_almost_equal(strain[2], gamma)   # γxy

    def test_rigid_body_translation_gives_zero_strain(self, unit_right_triangle):
        """Rigid translation should produce zero strain."""
        disp = np.array([
            [5.0, 3.0],
            [5.0, 3.0],
            [5.0, 3.0],
        ])
        strain = compute_element_strain("triangle", unit_right_triangle, disp)
        np.testing.assert_array_almost_equal(strain, 0.0)

    def test_3d_triangle_ignores_z(self):
        """A triangle with 3D coordinates should still produce 2D strain."""
        coords = np.array([
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],
            [0.0, 1.0, 5.0],
        ])
        disp = np.array([
            [0.0, 0.0],
            [0.01, 0.0],
            [0.0, 0.0],
        ])
        strain = compute_element_strain("triangle", coords, disp)
        np.testing.assert_almost_equal(strain[0], 0.01)

    def test_degenerate_triangle_raises(self):
        """Collinear nodes should raise ValueError."""
        coords = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ])
        with pytest.raises(ValueError, match="[Dd]egenerate"):
            compute_b_matrix("triangle", coords)


# --------------------------------------------------------------------------
# Tests: Tetrahedron B-matrix correctness
# --------------------------------------------------------------------------

class TestTetraBMatrix:

    def test_uniform_x_stretch(self, unit_tetrahedron):
        """u = [α·x, 0, 0] → εxx = α, all others zero."""
        alpha = 0.01
        disp = np.array([
            [0.0, 0.0, 0.0],
            [alpha, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        strain = compute_element_strain("tetra", unit_tetrahedron, disp)
        np.testing.assert_almost_equal(strain[0], alpha)   # εxx
        np.testing.assert_almost_equal(strain[1], 0.0)     # εyy
        np.testing.assert_almost_equal(strain[2], 0.0)     # εzz
        np.testing.assert_almost_equal(strain[3], 0.0)     # γxy
        np.testing.assert_almost_equal(strain[4], 0.0)     # γyz
        np.testing.assert_almost_equal(strain[5], 0.0)     # γxz

    def test_rigid_translation_gives_zero(self, unit_tetrahedron):
        disp = np.full((4, 3), [2.0, 3.0, 4.0])
        strain = compute_element_strain("tetra", unit_tetrahedron, disp)
        np.testing.assert_array_almost_equal(strain, 0.0)


# --------------------------------------------------------------------------
# Tests: Tet10 B-matrix correctness (quadratic 10-node tetrahedron)
# --------------------------------------------------------------------------

@pytest.fixture
def unit_tetrahedron_10():
    """Reference tet10: 4 corner nodes + 6 mid-edge nodes.
    Corners: (0,0,0), (1,0,0), (0,1,0), (0,0,1).
    Mid-edge nodes at midpoints of each edge (VTK/meshio ordering).
    """
    return np.array([
        # Corner nodes (0-3)
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        # Mid-edge nodes (4-9, VTK ordering)
        [0.5, 0.0, 0.0],  # edge 0-1
        [0.5, 0.5, 0.0],  # edge 1-2
        [0.0, 0.5, 0.0],  # edge 0-2
        [0.0, 0.0, 0.5],  # edge 0-3
        [0.5, 0.0, 0.5],  # edge 1-3
        [0.0, 0.5, 0.5],  # edge 2-3
    ])


class TestTetra10BMatrix:

    def test_shape(self, unit_tetrahedron_10):
        B = compute_b_matrix("tetra10", unit_tetrahedron_10)
        assert B.shape == (6, 30), f"Expected (6, 30), got {B.shape}"

    def test_uniform_x_stretch(self, unit_tetrahedron_10):
        """u = [α·x, 0, 0] → εxx = α, all others zero."""
        alpha = 0.01
        coords = unit_tetrahedron_10
        # Displacement proportional to x-coordinate
        disp = np.column_stack([
            alpha * coords[:, 0],
            np.zeros(10),
            np.zeros(10),
        ])
        strain = compute_element_strain("tetra10", coords, disp)
        np.testing.assert_almost_equal(strain[0], alpha, decimal=10)  # εxx
        np.testing.assert_almost_equal(strain[1], 0.0, decimal=10)    # εyy
        np.testing.assert_almost_equal(strain[2], 0.0, decimal=10)    # εzz
        np.testing.assert_almost_equal(strain[3], 0.0, decimal=10)    # γxy
        np.testing.assert_almost_equal(strain[4], 0.0, decimal=10)    # γyz
        np.testing.assert_almost_equal(strain[5], 0.0, decimal=10)    # γxz

    def test_rigid_translation_gives_zero(self, unit_tetrahedron_10):
        """Rigid translation should produce zero strain."""
        disp = np.full((10, 3), [2.0, 3.0, 4.0])
        strain = compute_element_strain("tetra10", unit_tetrahedron_10, disp)
        np.testing.assert_array_almost_equal(strain, 0.0)

    def test_corner_columns_are_zero_at_centroid(self, unit_tetrahedron_10):
        """Corner shape-function derivatives vanish at centroid (L_i = 1/4)."""
        B = compute_b_matrix("tetra10", unit_tetrahedron_10)
        # Corner columns are 0:12 (4 nodes * 3 DOFs)
        np.testing.assert_array_equal(B[:, 0:12], 0.0)
        # Mid-edge columns (12:30) must have non-zero entries
        assert np.linalg.norm(B[:, 12:30]) > 0.0

    def test_corner_perturbation_does_not_affect_centroid_strain(self, unit_tetrahedron_10):
        """Arbitrary corner node perturbations do not alter centroid strain."""
        coords = unit_tetrahedron_10
        disp_base = np.zeros((10, 3))
        disp_base[4:10, 0] = 0.01  # some mid-edge displacement

        strain_base = compute_element_strain("tetra10", coords, disp_base)

        disp_perturbed = disp_base.copy()
        # Large displacement perturbation on all 4 corners
        disp_perturbed[0:4, :] += np.array([
            [1.0, -2.0, 3.0],
            [0.5, 0.5, -0.5],
            [-1.2, 0.3, 0.8],
            [2.1, -1.0, 0.0],
        ])

        strain_pert = compute_element_strain("tetra10", coords, disp_perturbed)
        np.testing.assert_array_almost_equal(strain_pert, strain_base, decimal=14)



# --------------------------------------------------------------------------
# Tests: Quad B-matrix
# --------------------------------------------------------------------------

class TestQuadBMatrix:

    def test_uniform_x_stretch(self, unit_square_quad):
        alpha = 0.01
        disp = np.array([
            [0.0, 0.0],
            [alpha, 0.0],
            [alpha, 0.0],
            [0.0, 0.0],
        ])
        strain = compute_element_strain("quad", unit_square_quad, disp)
        np.testing.assert_almost_equal(strain[0], alpha)
        np.testing.assert_almost_equal(strain[1], 0.0)
        np.testing.assert_almost_equal(strain[2], 0.0)

    def test_rigid_translation_gives_zero(self, unit_square_quad):
        disp = np.full((4, 2), [10.0, -5.0])
        strain = compute_element_strain("quad", unit_square_quad, disp)
        np.testing.assert_array_almost_equal(strain, 0.0)


# --------------------------------------------------------------------------
# Tests: Hexahedron B-matrix
# --------------------------------------------------------------------------

class TestHexBMatrix:

    def test_uniform_x_stretch(self, unit_cube_hex):
        alpha = 0.01
        disp = np.zeros((8, 3))
        # Nodes with x=1 (nodes 1,2,5,6) get displacement alpha in x
        disp[1, 0] = alpha
        disp[2, 0] = alpha
        disp[5, 0] = alpha
        disp[6, 0] = alpha
        strain = compute_element_strain("hexahedron", unit_cube_hex, disp)
        np.testing.assert_almost_equal(strain[0], alpha)  # εxx
        np.testing.assert_almost_equal(strain[1], 0.0)    # εyy
        np.testing.assert_almost_equal(strain[2], 0.0)    # εzz

    def test_rigid_translation_gives_zero(self, unit_cube_hex):
        disp = np.full((8, 3), [1.0, 2.0, 3.0])
        strain = compute_element_strain("hexahedron", unit_cube_hex, disp)
        np.testing.assert_array_almost_equal(strain, 0.0)


# --------------------------------------------------------------------------
# Tests: Registry
# --------------------------------------------------------------------------

class TestRegistry:

    def test_unsupported_type_raises(self):
        coords = np.array([[0, 0], [1, 0], [0, 1]])
        with pytest.raises(ValueError, match="No B-matrix"):
            compute_b_matrix("polygon7", coords)

    def test_supported_types_list(self):
        types = get_supported_element_types()
        assert "triangle" in types
        assert "tetra" in types
        assert "tetra10" in types
