"""
differentiable_postprocess.py

Pure-PyTorch equivalents of the analytical postprocessing functions in
``models/postprocess.py``.

These are needed specifically inside ``meshgraphnet.py``'s forward pass,
where gradients must flow from the VM and SF loss terms back through
``sigma_pred``. The NumPy-based functions in ``postprocess.py`` break
the autograd graph and cannot be used for this purpose.

The ``models/postprocess.py`` functions are unchanged — they remain the
authoritative implementation for standalone analysis and validation.

Voigt order (project-wide convention):
    [σxx, σyy, σzz, σxy, σyz, σxz]
"""

import torch


def von_mises_torch(stress: torch.Tensor) -> torch.Tensor:
    """
    Compute von Mises equivalent stress from a Voigt-notation stress tensor.

    Parameters
    ----------
    stress : torch.Tensor
        Stress in Voigt notation, shape ``(..., 6)``.
        Column order: ``[σxx, σyy, σzz, σxy, σyz, σxz]``.

    Returns
    -------
    torch.Tensor
        Von Mises stress, shape ``(...,)``. Always non-negative.
    """
    sxx = stress[..., 0]
    syy = stress[..., 1]
    szz = stress[..., 2]
    sxy = stress[..., 3]
    syz = stress[..., 4]
    sxz = stress[..., 5]

    vm_sq = 0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
        + 6.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
    )
    return torch.sqrt(vm_sq.clamp(min=0.0))


def safety_factor_torch(vm: torch.Tensor, yield_strength: float) -> torch.Tensor:
    """
    Compute safety factor as yield strength / von Mises stress.

    Parameters
    ----------
    vm : torch.Tensor
        Von Mises stress values, any shape.
    yield_strength : float
        Material yield strength (same units as ``vm``).

    Returns
    -------
    torch.Tensor
        Safety factor, same shape as ``vm``.
        Denominator is clamped to 1e-8 to avoid division by zero.
    """
    return yield_strength / vm.clamp(min=1e-8)
