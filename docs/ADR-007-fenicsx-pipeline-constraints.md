# ADR-007: FEniCSx Pipeline Constraints

**Status:** Accepted
**Date:** 2026-08-12
**Deciders:** Project owner

## Context

ADR-006 dropped SFEM and committed to a FEniCSx synthetic dataset.
During review of the FEM pipeline verification plan, six integration
challenges were identified that affect the dataset generator, the GNN
model, and the interface between them. This ADR captures the constraints
and decisions for each.

---

## Challenge 1 — HDF5 Schema

The new FEniCSx pipeline must produce `.h5` files that include
ground-truth **strain** (absent from SFEM). The H5Parser must handle
both legacy SFEM files (historical) and new FEniCSx files.

### Decision

Extend the existing H5Parser with a **version-aware** approach:
detect the presence of a `Strain` key to distinguish FEniCSx files
from legacy SFEM files. No new parser class needed.

### Required HDF5 schema (FEniCSx)

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `Vertices` | `(N, 3)` | float64 | Node coordinates |
| `Facets_tet10` | `(E, 10)` | int64 | Tet10 element connectivity (see ADR-008) |
| `IsFixed` | `(N,)` | float64 | Mechanical constraint flag (0/1) |
| `IsLoaded` | `(N,)` | float64 | Applied traction flag (0/1) |
| `IsSurfaceNode` | `(N,)` | float64 | Surface membership flag (0/1) |
| `LoadForces` | `(N, 3)` | float64 | Per-node applied force vector |
| `u` | `(N, 3)` | float64 | Displacement field |
| `StressVoigt` | `(N, 6)` | float64 | Stress in Voigt: `[xx, yy, zz, xy, yz, xz]` |
| `VonMises` | `(N,)` | float64 | Von Mises equivalent stress |

> **Note (2026-09-01):** The original schema listed `Facets (E, 4)`,
> `Fixed_Facet (N, 2)`, `Strain (N, 6)`, and `StressTensor (N, 3, 3)`.
> Per ADR-008, connectivity is now tet10 `(E, 10)` via `Facets_tet10`.
> Boundary flags are split into separate per-node arrays. Stress is
> stored in Voigt form directly (`StressVoigt`). Strain is derived at
> training time via inverse Hooke's law (see ADR-009, Decision 2 note
> in dataloader).

**Voigt order matches the project-wide convention:**
`[xx, yy, zz, xy, yz, xz]` (see ARCHITECTURE.md).

**Shear convention:** Engineering shear strain (`gamma = 2 * epsilon_ij`)
for off-diagonal components, matching the B-matrix output in
`physics_bridge.py` and `element_formulas.py`.


---

## Challenge 2 — P95 Scaling + Peak-Stress Safety Check

Load scaling uses the 95th-percentile von Mises stress as the
denominator to avoid singularity-driven suppression:

    scale = (yield / target_SF) / P95_vm

But if `peak_vm >> P95_vm`, the scaled peak can exceed the material's
ultimate tensile strength (UTS), producing samples in a regime that
linear-elastic FEA cannot model.

### Decision

After scaling, apply a **hard cap check**:

    if scaled_peak_vm > 0.9 * UTS:
        discard sample

For Domex 420MC: UTS range is 480-620 MPa, so the conservative cap is
`0.9 * 480 = 432 MPa`. Samples exceeding this are discarded, not
rescaled (rescaling would change the target SF).

```yaml
load_scaling:
  stress_percentile: 95
  peak_stress_cap: 432.0e6  # 0.9 * min(UTS) — discard if exceeded
```

---

## Challenge 3 — Safety Factor Range and Linear Elasticity

### Decision

**SF < 1.0 is banned for v1.**

For σ_yield = 420 MPa, SF = 0.8 would target 525 MPa — above yield.
The entire architecture (linear-elastic FEA, Hooke's law in the physics
bridge, B-matrix strain) assumes the material stays elastic. Training on
samples that violate this assumption teaches physics the constitutive
model cannot represent.

```yaml
load_scaling:
  safety_factor_targets: [1.2, 1.5, 2.0, 3.0, 5.0]  # all >= 1.0
  # SF < 1.0 banned — requires nonlinear material model (v2+)
```

This can be revisited in v2 if a nonlinear material model is introduced.

---

## Challenge 4 — CG2 Downstream Work

Moving from CG1 (linear) to CG2 (quadratic) tetrahedra is **not** a
drop-in replacement. The following code changes are required in the
FEM pipeline (not in this repo — these are constraints on the dataset
generator):

1. **B-matrix** — no longer constant per element; must be evaluated at
   quadrature points or corner nodes.
2. **Coherence check** — must compare at specific evaluation points,
   not one value per element.
3. **Strain/stress recovery** — nodal values must be extracted at
   corner nodes from the CG2 solution.
4. **Nodal averaging** — stress at shared corner nodes must be averaged
   across contributing elements (standard FE discontinuity).
5. **Compute budget** — CG2 roughly doubles DOF count. Run a timing
   pilot (~30 samples) before full generation.
6. **Tests** — coherence tests must exercise the CG2 path.

**Impact on this repo (gnn_project_version_2):**

The `physics_bridge.py` B-matrix uses the linear-tet formula on
corner-node displacements. Since FEniCSx exports corner nodes only
with `(E, 4)` connectivity, this is an approximation — the true CG2
strain varies within the element, but we treat it as constant.
The strain correction MLP (`delta_eps`) exists precisely to learn
this gap. No code change needed in this repo for v1.

---

## Challenge 5 — Linear Scaling Validity Gate

The exact linear scaling design (`F -> alpha*F => u,eps,sigma -> alpha*(u,eps,sigma)`)
is only valid when the stiffness matrix `K` does not change with
deformation. This holds when geometry changes are small.

### Decision

Enforce a geometric-linearity gate in the dataset generator:

```yaml
load_sweep:
  max_displacement_fraction_of_length: 0.05  # delta/L < 5%
```

This is a **K-invariance check tied to the linear scaling assumption**,
not a strain validity check (material strain for this steel at yield
is only ~0.2%). Samples exceeding this threshold are discarded.

A separate local strain diagnostic is logged for traceability but does
not gate sample acceptance:

```yaml
validation:
  max_local_strain_diagnostic: 0.02  # informational only
```

---

## Challenge 6 — Graph Diameter vs. GNN Receptive Field

The GNN's processor stack has 15 message-passing layers, giving a
nominal receptive field of 15 hops. Structures with graph diameter
significantly exceeding this (e.g., elongated bars) may have nodes
that cannot communicate within 15 hops.

### Decision

**No hard warning threshold for v1.** Instead:

1. The **global broadcast** mechanism (global vector updated and
   broadcast to every node at every MP layer) partially mitigates
   the receptive-field limitation — every node sees graph-level
   context regardless of diameter.
2. The per-structure evaluation script (`tests/eval_per_structure.py`)
   will empirically measure whether elongated structures with
   diameter > 15 still achieve acceptable accuracy.
3. If the evaluation shows systematic degradation on high-diameter
   structures, we will add a `max_graph_diameter_warning` threshold
   in a future ADR.

```yaml
validation:
  max_graph_diameter_warning: null  # monitored empirically, not gated
```

---

## Consequences

- The FEniCSx pipeline spec is now formally captured, not just in the
  verification document.
- SF < 1.0 is banned, simplifying the training regime.
- CG2 work is explicitly scoped — no surprises during integration.
- The elongated-bar hypothesis (global broadcast compensates for
  diameter > 15) will be tested empirically post-training.
- All 6 challenges have clear decisions or explicit "test and measure"
  plans.
