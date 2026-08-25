"""
postprocess.py

Pure analytical functions for computing derived mechanical quantities.
These are NOT nn.Modules -- they contain no learned parameters and are
used both by the deterministic strain→stress pipeline (Decoder B) and
by standalone postprocessing.

See ADR-005 decisions #3 and #4:
  - Stress is predicted/computed, not these derived quantities.
  - Von Mises and safety factor are exact algebraic functions.
  - Hooke's law is the full linear-elastic constitutive relation.

All functions accept and return NumPy arrays. Torch-tensor overloads
can be added later if needed for backprop through the analytical path.
"""

import numpy as np


# ======================================================================
# Hooke's Law  (σ = C · ε)
# ======================================================================

def hookes_law(
    strain: np.ndarray,
    E: float,
    nu: float,
    mode: str = "3d",
) -> np.ndarray:
    """
    Compute stress from strain using isotropic linear-elastic Hooke's law.

    Parameters
    ----------
    strain : np.ndarray
        Strain in Voigt notation.

        - **3D mode:** shape ``(..., 6)`` →
          ``[εxx, εyy, εzz, γxy, γyz, γxz]``.
        - **plane_stress / plane_strain:** shape ``(..., 3)`` →
          ``[εxx, εyy, γxy]``.

    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio (dimensionless). Must satisfy 0 < ν < 0.5 for
        3D/plane-strain, and 0 < ν < 1 for plane-stress.
    mode : str
        One of ``"3d"``, ``"plane_stress"``, or ``"plane_strain"``.

    Returns
    -------
    np.ndarray
        Stress in Voigt notation, same shape as ``strain``.

        - **3D:** ``[σxx, σyy, σzz, σxy, σyz, σxz]``.
        - **plane_stress / plane_strain:** ``[σxx, σyy, σxy]``.

    Raises
    ------
    ValueError
        If ``mode`` is not one of the three valid strings, or if the
        strain array's last dimension doesn't match the expected size.
    """
    C = _elasticity_matrix(E, nu, mode)
    expected_dim = C.shape[0]

    if strain.shape[-1] != expected_dim:
        raise ValueError(
            f"Strain last dimension is {strain.shape[-1]}, "
            f"expected {expected_dim} for mode='{mode}'."
        )

    # Support batched strain: (..., n) @ (n, n) → (..., n)
    return strain @ C.T


# ======================================================================
# Von Mises Stress
# ======================================================================

def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    """
    Compute von Mises equivalent stress from a stress tensor in Voigt form.

    Parameters
    ----------
    stress : np.ndarray
        Stress in Voigt notation.

        - **3D:** shape ``(..., 6)`` →
          ``[σxx, σyy, σzz, σxy, σyz, σxz]``.
        - **2D:** shape ``(..., 3)`` →
          ``[σxx, σyy, σxy]``, with σzz = σyz = σxz = 0 implied.

    Returns
    -------
    np.ndarray
        Von Mises stress, shape ``(...)``. Always non-negative.
    """
    ndim = stress.shape[-1]

    if ndim == 6:
        sxx = stress[..., 0]
        syy = stress[..., 1]
        szz = stress[..., 2]
        sxy = stress[..., 3]
        syz = stress[..., 4]
        sxz = stress[..., 5]
    elif ndim == 3:
        sxx = stress[..., 0]
        syy = stress[..., 1]
        szz = np.zeros_like(sxx)
        sxy = stress[..., 2]
        syz = np.zeros_like(sxx)
        sxz = np.zeros_like(sxx)
    else:
        raise ValueError(
            f"Stress last dimension must be 3 (2D) or 6 (3D), got {ndim}."
        )

    # σ_vm = sqrt(0.5 * [(σxx-σyy)² + (σyy-σzz)² + (σzz-σxx)²
    #                      + 6(σxy² + σyz² + σxz²)])
    vm_sq = 0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
        + 6.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
    )
    return np.sqrt(np.maximum(vm_sq, 0.0))


# ======================================================================
# Safety Factor
# ======================================================================

def safety_factor(
    von_mises: np.ndarray,
    yield_strength: float,
) -> np.ndarray:
    """
    Compute safety factor as yield strength / von Mises stress.

    Parameters
    ----------
    von_mises : np.ndarray
        Von Mises stress values, any shape.
    yield_strength : float
        Material yield strength (same units as ``von_mises``).

    Returns
    -------
    np.ndarray
        Safety factor, same shape. Where von Mises is zero, returns
        ``np.inf`` (infinite safety margin).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        sf = yield_strength / von_mises
    # Replace NaN (0/0) with inf (zero stress → infinite safety)
    sf = np.where(von_mises == 0.0, np.inf, sf)
    return sf


# ======================================================================
# Internal: Elasticity matrix construction
# ======================================================================

def _elasticity_matrix(E: float, nu: float, mode: str) -> np.ndarray:
    """
    Build the constitutive (elasticity) matrix C for Hooke's law.

    Returns
    -------
    np.ndarray
        Symmetric elasticity matrix.

        - **3D:** shape ``(6, 6)``.
        - **plane_stress / plane_strain:** shape ``(3, 3)``.
    """
    if mode == "3d":
        return _elasticity_3d(E, nu)
    elif mode == "plane_stress":
        return _elasticity_plane_stress(E, nu)
    elif mode == "plane_strain":
        return _elasticity_plane_strain(E, nu)
    else:
        raise ValueError(
            f"Unknown mode '{mode}'. "
            "Choose from '3d', 'plane_stress', 'plane_strain'."
        )


def _elasticity_3d(E: float, nu: float) -> np.ndarray:
    """
    3D isotropic elasticity matrix (6×6).

    Voigt ordering: [σxx, σyy, σzz, σxy, σyz, σxz].
    Shear terms use engineering strain (γ = 2ε), so the matrix
    entries for shear are G = E / (2(1+ν)), not 2G.
    """
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))

    C = np.array([
        [lam + 2*G, lam,       lam,       0, 0, 0],
        [lam,       lam + 2*G, lam,       0, 0, 0],
        [lam,       lam,       lam + 2*G, 0, 0, 0],
        [0,         0,         0,         G, 0, 0],
        [0,         0,         0,         0, G, 0],
        [0,         0,         0,         0, 0, G],
    ], dtype=np.float64)
    return C


def _elasticity_plane_stress(E: float, nu: float) -> np.ndarray:
    """
    Plane stress elasticity matrix (3×3).

    Voigt ordering: [σxx, σyy, σxy].
    """
    factor = E / (1.0 - nu ** 2)
    C = factor * np.array([
        [1.0, nu,  0.0],
        [nu,  1.0, 0.0],
        [0.0, 0.0, (1.0 - nu) / 2.0],
    ], dtype=np.float64)
    return C


def _elasticity_plane_strain(E: float, nu: float) -> np.ndarray:
    """
    Plane strain elasticity matrix (3×3).

    Voigt ordering: [σxx, σyy, σxy].
    """
    factor = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C = factor * np.array([
        [1.0 - nu, nu,       0.0],
        [nu,       1.0 - nu, 0.0],
        [0.0,      0.0,      (1.0 - 2.0 * nu) / 2.0],
    ], dtype=np.float64)
    return C
