"""
loss.py

Weighted, normalised multi-term loss for MeshGraphNet training.

Loss terms
----------
All terms are MSE on normalised targets (divided by per-field standard
deviation computed from the training set). This prevents the numerically
large stress and strain values (MPa scale) from dominating the
millimetre-scale displacement terms.

    L_u         MSE(u_pred       / σ_u,    u_true    / σ_u)    weight 1.0
    L_sigma     MSE(sigma_pred   / σ_sigma, sigma_true/ σ_sigma) weight 0.5
    L_eps       MSE(eps_corrected/ σ_eps,  eps_true  / σ_eps)   weight 0.3
    L_eps_corr  MSE(eps_corrected/ σ_eps,  eps_true  / σ_eps)   weight 0.3 (*)
    L_vm        MSE(vm           / σ_vm,   vm_true   / σ_vm)    weight 0.2

(*) L_eps_corr is an L2 penalty on ||Delta_eps||.  It enforces the
    identity prior: Delta_eps should be a small correction, not a full
    remapping.  Without it, the correction MLP can absorb the entire
    strain-to-stress mapping, destroying the physical meaning of
    eps_corrected.

Field norms
-----------
``field_stds`` is a dict of per-field scalar standard deviations computed
once from the training set before training begins:
    {
        "u": float,       displacement std (m)
        "sigma": float,   stress std (Pa)
        "eps": float,     strain std (dimensionless)
        "vm": float,      von Mises std (Pa)
    }

These are passed at construction time and registered as non-trainable
buffers so they move with the model when ``.to(device)`` is called.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MeshGraphNetLoss(nn.Module):
    """
    Weighted multi-term MSE loss with per-field normalisation.

    Parameters
    ----------
    field_stds : dict
        Per-field standard deviations from the training set.
        Keys: ``"u"``, ``"sigma"``, ``"eps"``, ``"vm"``.
        Values: positive floats.
    w_u : float
        Weight for displacement loss. Default 1.0.
    w_sigma : float
        Weight for stress loss. Default 0.5.
    w_eps : float
        Weight for corrected-strain loss. Default 0.3.
    w_eps_corr : float
        Weight for the Delta_eps supervision term. Default 0.3.
    w_vm : float
        Weight for von Mises loss. Default 0.2.
    """

    def __init__(
        self,
        field_stds: Dict[str, float],
        w_u: float = 1.0,
        w_sigma: float = 0.5,
        w_eps: float = 0.3,
        w_eps_corr: float = 0.3,
        w_vm: float = 0.2,
    ) -> None:
        super().__init__()

        # Register normalisation constants as non-trainable buffers
        for field, std in field_stds.items():
            if std <= 0.0:
                raise ValueError(
                    f"field_stds['{field}'] must be positive, got {std}"
                )
            self.register_buffer(f"_std_{field}", torch.tensor(std, dtype=torch.float32))

        self.w_u = w_u
        self.w_sigma = w_sigma
        self.w_eps = w_eps
        self.w_eps_corr = w_eps_corr
        self.w_vm = w_vm

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the total loss and individual term breakdown.

        Parameters
        ----------
        preds : dict
            Model output dictionary from ``MeshGraphNet.forward()``.
            Expected keys: ``"u_pred"``, ``"sigma_pred"``,
            ``"eps_corrected"``, ``"delta_eps"``, ``"vm"``.
        targets : dict
            Ground-truth tensors. Expected keys:
            ``"u"`` (N,3), ``"sigma"`` (N,6), ``"eps"`` (N,6),
            ``"vm"`` (N,) or (N,1).
            Missing keys are silently skipped (term weight → 0).

        Returns
        -------
        dict with keys:
            ``"total"``     — weighted sum, scalar
            ``"L_u"``       — displacement MSE (normalised)
            ``"L_sigma"``   — stress MSE (normalised)
            ``"L_eps"``     — corrected-strain MSE (normalised)
            ``"L_eps_corr"``— Delta_eps supervision MSE (normalised)
            ``"L_vm"``      — von Mises MSE (normalised)
        """
        losses: Dict[str, torch.Tensor] = {}
        total = torch.tensor(0.0, device=next(iter(preds.values())).device)

        # -- Displacement --
        if "u" in targets:
            std = self._std_u  # type: ignore[attr-defined]
            losses["L_u"] = F.mse_loss(preds["u_pred"] / std, targets["u"] / std)
            total = total + self.w_u * losses["L_u"]

        # -- Stress --
        if "sigma" in targets:
            std = self._std_sigma  # type: ignore[attr-defined]
            losses["L_sigma"] = F.mse_loss(
                preds["sigma_pred"] / std, targets["sigma"] / std
            )
            total = total + self.w_sigma * losses["L_sigma"]

        # -- Corrected strain (eps_corrected vs ground-truth strain) --
        if "eps" in targets:
            std = self._std_eps  # type: ignore[attr-defined]
            losses["L_eps"] = F.mse_loss(
                preds["eps_corrected"] / std, targets["eps"] / std
            )
            total = total + self.w_eps * losses["L_eps"]

            # Delta_eps regularisation — penalise the magnitude of the
            # correction to enforce the identity prior. Without this,
            # the correction MLP can absorb the full strain-to-stress
            # mapping, making eps_corrected semantically meaningless.
            #
            # Normalised by std**2 (strain enters squared here) so this
            # term sits on the same ~1.0 scale as the other losses. Left
            # unnormalised, its raw magnitude is ~(1e-4)**2 = 1e-8 versus
            # ~1.0 for the other terms; an inverse-magnitude adaptive
            # loss balancer (see gnn_bridge/trainer.py) would then assign
            # it a weight around 5.0 while crushing every other term's
            # weight to ~1e-7, starving displacement/stress/vm of
            # gradient almost entirely. See docs/known_bugs.md.
            losses["L_eps_corr"] = (preds["delta_eps"] ** 2).mean() / (std ** 2)
            total = total + self.w_eps_corr * losses["L_eps_corr"]

        # -- Von Mises --
        if "vm" in targets:
            std = self._std_vm  # type: ignore[attr-defined]
            vm_pred = preds["vm"].squeeze(-1)
            vm_true = targets["vm"].squeeze(-1)
            losses["L_vm"] = F.mse_loss(vm_pred / std, vm_true / std)
            total = total + self.w_vm * losses["L_vm"]

        losses["total"] = total
        return losses

    def extra_repr(self) -> str:
        return (
            f"w_u={self.w_u}, w_sigma={self.w_sigma}, "
            f"w_eps={self.w_eps}, w_eps_corr={self.w_eps_corr}, "
            f"w_vm={self.w_vm}"
        )
