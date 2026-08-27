"""
models package — GNN architecture and analytical postprocessing.

Public API
----------
MeshGraphNet      : top-level GNN surrogate (encoder + processor + decoder
                    + physics bridge + stress net)
MeshGraphNetLoss  : weighted normalised multi-term loss
PhysicsBridge     : zero-parameter deterministic physics layer
MLp               : shared MLP building block

Analytical postprocessing (NumPy, no learned parameters):
    postprocess.hookes_law
    postprocess.von_mises_stress
    postprocess.safety_factor

Differentiable postprocessing (torch, for use inside forward passes):
    differentiable_postprocess.von_mises_torch
    differentiable_postprocess.safety_factor_torch
"""

from models.meshgraphnet import MeshGraphNet
from models.loss import MeshGraphNetLoss
from models.physics_bridge import PhysicsBridge
from models.mlp import MLP

__all__ = [
    "MeshGraphNet",
    "MeshGraphNetLoss",
    "PhysicsBridge",
    "MLP",
]
