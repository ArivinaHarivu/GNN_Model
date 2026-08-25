"""
Smoke test for the complete MeshGraphNet pipeline.

Verifies:
1. All imports work
2. Forward pass produces correct output shapes
3. PhysicsBridge has zero trainable parameters
4. Loss function runs and returns all expected keys
5. Backward pass works (gradients flow)
6. Gradient isolation: u_pred has no grad from stress/vm losses
"""

import torch
from graph_builder.mesh_data import MeshData
from models import MeshGraphNet, MeshGraphNetLoss


def make_synthetic_data(N=20, E_edges=60, E_elem=10):
    """Create a minimal synthetic MeshData graph for testing.

    Uses a grid of node positions and constructs valid (non-degenerate)
    tetrahedra by picking 4 distinct nodes with non-zero volume.
    """
    # Create a small 3D grid of positions to avoid degenerate tetrahedra
    pos = torch.randn(N, 3) * 10.0  # spread out to avoid near-singular Jacobians

    # Build valid tetrahedra: pick 4 distinct nodes per element
    # Using modular arithmetic to ensure distinct indices
    elem_conn = torch.zeros(E_elem, 4, dtype=torch.long)
    for i in range(E_elem):
        base = i % (N - 3)
        elem_conn[i] = torch.tensor([base, base + 1, base + 2, base + 3])

    return MeshData(
        x=torch.randn(N, 8),
        edge_attr=torch.randn(E_edges, 4),
        u=torch.randn(1, 1),
        edge_index=torch.randint(0, N, (2, E_edges)),
        pos=pos,
        elem_conn=elem_conn,
    )


def test_forward_shapes():
    data = make_synthetic_data()
    model = MeshGraphNet(node_in_dim=8, edge_in_dim=4, global_in_dim=1)
    out = model(data)

    N = data.x.size(0)
    assert out["u_pred"].shape == (N, 3), f"u_pred shape: {out['u_pred'].shape}"
    assert out["sigma_pred"].shape == (N, 6), f"sigma_pred shape: {out['sigma_pred'].shape}"
    assert out["eps_corrected"].shape == (N, 6), f"eps_corrected shape: {out['eps_corrected'].shape}"
    assert out["delta_eps"].shape == (N, 6), f"delta_eps shape: {out['delta_eps'].shape}"
    assert out["vm"].shape == (N,), f"vm shape: {out['vm'].shape}"
    assert out["sf"].shape == (N,), f"sf shape: {out['sf'].shape}"
    print("  [PASS] Forward shapes correct")


def test_physics_bridge_zero_params():
    model = MeshGraphNet()
    pb_params = sum(p.numel() for p in model.physics_bridge.parameters())
    assert pb_params == 0, f"PhysicsBridge has {pb_params} params, expected 0"
    print("  [PASS] PhysicsBridge has 0 trainable parameters")


def test_loss_function():
    data = make_synthetic_data()
    model = MeshGraphNet()
    out = model(data)

    N = data.x.size(0)
    targets = {
        "u": torch.randn(N, 3),
        "sigma": torch.randn(N, 6),
        "eps": torch.randn(N, 6),
        "vm": torch.randn(N).abs(),  # VM is always positive
    }

    loss_fn = MeshGraphNetLoss(
        field_stds={"u": 1e-4, "sigma": 1e8, "eps": 1e-3, "vm": 1e8},
    )
    losses = loss_fn(out, targets)

    expected_keys = {"total", "L_u", "L_sigma", "L_eps", "L_eps_corr", "L_vm"}
    assert expected_keys == set(losses.keys()), f"Missing keys: {expected_keys - set(losses.keys())}"
    assert losses["total"].requires_grad, "Total loss must have requires_grad=True"
    print(f"  [PASS] Loss keys correct, total={losses['total'].item():.4f}")


def test_backward_pass():
    data = make_synthetic_data()
    model = MeshGraphNet()
    out = model(data)

    N = data.x.size(0)
    targets = {
        "u": torch.randn(N, 3),
        "sigma": torch.randn(N, 6),
        "eps": torch.randn(N, 6),
        "vm": torch.randn(N).abs(),
    }
    loss_fn = MeshGraphNetLoss(
        field_stds={"u": 1e-4, "sigma": 1e8, "eps": 1e-3, "vm": 1e8},
    )
    losses = loss_fn(out, targets)
    losses["total"].backward()

    # Check that some parameters have non-zero gradients
    has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.parameters()
    )
    assert has_grad, "No parameters received gradients after backward()"
    print("  [PASS] Backward pass runs, gradients flow")


def test_gradient_isolation():
    """Verify that stress/vm losses do NOT flow back to displacement decoder."""
    data = make_synthetic_data()
    model = MeshGraphNet()

    # Forward pass
    out = model(data)
    N = data.x.size(0)

    # Compute only the stress loss (not displacement loss)
    loss_fn = MeshGraphNetLoss(
        field_stds={"u": 1e-4, "sigma": 1e8, "eps": 1e-3, "vm": 1e8},
        w_u=0.0,      # Zero weight on displacement
        w_sigma=1.0,
        w_eps=1.0,
        w_eps_corr=1.0,
        w_vm=1.0,
    )
    targets = {
        "u": torch.randn(N, 3),
        "sigma": torch.randn(N, 6),
        "eps": torch.randn(N, 6),
        "vm": torch.randn(N).abs(),
    }
    losses = loss_fn(out, targets)
    losses["total"].backward()

    # The displacement decoder should have zero gradients because:
    # 1. w_u = 0 (no L_u gradient)
    # 2. eps_physics is detached from u_pred (no gradient through physics bridge)
    for name, p in model.displacement_decoder.named_parameters():
        if p.grad is not None:
            grad_norm = p.grad.abs().sum().item()
            assert grad_norm == 0.0, (
                f"Gradient isolation violated: {name} has grad norm {grad_norm}"
            )
    print("  [PASS] Gradient isolation: displacement decoder has zero gradients from stress losses")


def test_param_count():
    """Report total parameter count as a sanity check."""
    model = MeshGraphNet()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [INFO] Total params: {total:,}  Trainable: {trainable:,}")


if __name__ == "__main__":
    print("=" * 60)
    print("MeshGraphNet Smoke Tests")
    print("=" * 60)

    test_forward_shapes()
    test_physics_bridge_zero_params()
    test_loss_function()
    test_backward_pass()
    test_gradient_isolation()
    test_param_count()

    print("=" * 60)
    print("ALL SMOKE TESTS PASSED")
    print("=" * 60)
