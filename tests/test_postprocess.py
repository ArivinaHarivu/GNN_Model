"""
Tests for models.postprocess (Hooke's law, von Mises, safety factor).
"""

import numpy as np
import pytest

from models.postprocess import hookes_law, safety_factor, von_mises_stress


# ======================================================================
# Hooke's law
# ======================================================================

class TestHookesLaw:

    # ---- 3D ----

    def test_3d_zero_strain_gives_zero_stress(self):
        strain = np.zeros(6)
        stress = hookes_law(strain, E=200e9, nu=0.3, mode="3d")
        np.testing.assert_array_almost_equal(stress, 0.0)

    def test_3d_uniaxial_x(self):
        """εxx = 0.001, all others zero → σxx = E·εxx / (1-ν²) equivalent,
        but in 3D the relationship is more complex."""
        E, nu = 200e9, 0.3
        exx = 0.001
        strain = np.array([exx, 0, 0, 0, 0, 0])
        stress = hookes_law(strain, E, nu, mode="3d")

        # In 3D unconstrained uniaxial (all stress but σxx zero) this
        # isn't the right check — here we're imposing strain, not stress.
        # With ε = [exx, 0, 0, 0, 0, 0]:
        #   σxx = (λ + 2G)·exx
        #   σyy = σzz = λ·exx
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        G = E / (2 * (1 + nu))
        expected_sxx = (lam + 2 * G) * exx
        expected_syy = lam * exx

        np.testing.assert_almost_equal(stress[0], expected_sxx)
        np.testing.assert_almost_equal(stress[1], expected_syy)
        np.testing.assert_almost_equal(stress[2], expected_syy)
        np.testing.assert_almost_equal(stress[3], 0.0)

    def test_3d_pure_shear(self):
        """γxy = 0.001, all others zero → σxy = G · γxy."""
        E, nu = 200e9, 0.3
        gamma = 0.001
        strain = np.array([0, 0, 0, gamma, 0, 0])
        stress = hookes_law(strain, E, nu, mode="3d")
        G = E / (2 * (1 + nu))
        np.testing.assert_almost_equal(stress[3], G * gamma)

    def test_3d_batched(self):
        """Multiple strain vectors at once."""
        E, nu = 200e9, 0.3
        strain = np.array([
            [0.001, 0, 0, 0, 0, 0],
            [0, 0.001, 0, 0, 0, 0],
        ])
        stress = hookes_law(strain, E, nu, mode="3d")
        assert stress.shape == (2, 6)
        # Symmetry: same magnitude applied in x vs y
        np.testing.assert_almost_equal(stress[0, 0], stress[1, 1])

    # ---- Plane stress ----

    def test_plane_stress_shape(self):
        strain = np.array([0.001, 0, 0])
        stress = hookes_law(strain, E=200e9, nu=0.3, mode="plane_stress")
        assert stress.shape == (3,)

    def test_plane_stress_uniaxial(self):
        """εxx = ε, εyy = 0, γxy = 0 → σxx = E·ε/(1-ν²), σyy = νE·ε/(1-ν²)."""
        E, nu = 200e9, 0.3
        exx = 0.001
        strain = np.array([exx, 0, 0])
        stress = hookes_law(strain, E, nu, mode="plane_stress")
        factor = E / (1 - nu ** 2)
        np.testing.assert_almost_equal(stress[0], factor * exx)
        np.testing.assert_almost_equal(stress[1], factor * nu * exx)
        np.testing.assert_almost_equal(stress[2], 0.0)

    # ---- Plane strain ----

    def test_plane_strain_shape(self):
        strain = np.array([0.001, 0, 0])
        stress = hookes_law(strain, E=200e9, nu=0.3, mode="plane_strain")
        assert stress.shape == (3,)

    # ---- Error handling ----

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            hookes_law(np.zeros(6), 200e9, 0.3, mode="invalid")

    def test_wrong_strain_dimension_raises(self):
        with pytest.raises(ValueError, match="Strain last dimension"):
            hookes_law(np.zeros(4), 200e9, 0.3, mode="3d")


# ======================================================================
# Von Mises stress
# ======================================================================

class TestVonMisesStress:

    def test_zero_stress_gives_zero_vm(self):
        vm = von_mises_stress(np.zeros(6))
        np.testing.assert_almost_equal(vm, 0.0)

    def test_uniaxial_x(self):
        """σxx = σ, all others zero → σ_vm = σ."""
        sigma = 100e6
        stress = np.array([sigma, 0, 0, 0, 0, 0])
        vm = von_mises_stress(stress)
        np.testing.assert_almost_equal(vm, sigma)

    def test_hydrostatic_gives_zero(self):
        """Equal triaxial stress → σ_vm = 0 (no deviatoric component)."""
        p = 50e6
        stress = np.array([p, p, p, 0, 0, 0])
        vm = von_mises_stress(stress)
        np.testing.assert_almost_equal(vm, 0.0)

    def test_pure_shear_3d(self):
        """σxy = τ, all others zero → σ_vm = √3 · τ."""
        tau = 100e6
        stress = np.array([0, 0, 0, tau, 0, 0])
        vm = von_mises_stress(stress)
        np.testing.assert_almost_equal(vm, np.sqrt(3) * tau)

    def test_2d_stress(self):
        """2D: [σxx, σyy, σxy] with σzz = 0 implied."""
        sigma = 100e6
        stress_2d = np.array([sigma, 0, 0])
        vm = von_mises_stress(stress_2d)
        np.testing.assert_almost_equal(vm, sigma)

    def test_batched(self):
        """Multiple stress vectors at once."""
        stress = np.array([
            [100e6, 0, 0, 0, 0, 0],
            [0, 100e6, 0, 0, 0, 0],
        ])
        vm = von_mises_stress(stress)
        assert vm.shape == (2,)
        np.testing.assert_almost_equal(vm[0], 100e6)
        np.testing.assert_almost_equal(vm[1], 100e6)

    def test_always_non_negative(self):
        """Von Mises stress should never be negative."""
        rng = np.random.default_rng(42)
        for _ in range(100):
            stress = rng.normal(0, 1e8, size=6)
            vm = von_mises_stress(stress)
            assert vm >= 0.0


# ======================================================================
# Safety factor
# ======================================================================

class TestSafetyFactor:

    def test_basic(self):
        vm = np.array([100e6])
        sf = safety_factor(vm, yield_strength=250e6)
        np.testing.assert_almost_equal(sf, 2.5)

    def test_zero_stress_gives_inf(self):
        vm = np.array([0.0])
        sf = safety_factor(vm, yield_strength=250e6)
        assert np.isinf(sf[0])

    def test_batched(self):
        vm = np.array([50e6, 100e6, 250e6])
        sf = safety_factor(vm, yield_strength=250e6)
        np.testing.assert_almost_equal(sf[0], 5.0)
        np.testing.assert_almost_equal(sf[1], 2.5)
        np.testing.assert_almost_equal(sf[2], 1.0)

    def test_overstressed_below_one(self):
        vm = np.array([500e6])
        sf = safety_factor(vm, yield_strength=250e6)
        assert sf[0] < 1.0
        np.testing.assert_almost_equal(sf[0], 0.5)


# ======================================================================
# Integration: strain → stress → von Mises → safety factor
# ======================================================================

class TestFullPipeline:

    def test_strain_to_safety_factor(self):
        """End-to-end: strain → Hooke → von Mises → safety factor."""
        E = 200e9
        nu = 0.3
        yield_strength = 250e6

        strain = np.array([0.001, -0.0003, -0.0003, 0, 0, 0])
        stress = hookes_law(strain, E, nu, mode="3d")
        vm = von_mises_stress(stress)
        sf = safety_factor(np.array([vm]), yield_strength)

        assert vm > 0
        assert sf[0] > 0
