# ADR-008: Tet10 Quadratic Elements

**Status:** Accepted
**Date:** 2026-08-26
**Deciders:** Project owner

## Context

The original architecture used 4-node linear tetrahedra (tet4, constant
strain elements) throughout the pipeline: H5 parser, B-matrix formulas,
PyTorch physics bridge, graph builder, and edge extraction. Linear
tetrahedra suffer from parasitic shear strain in bending (volumetric
locking), producing artificially stiff responses. This is a well-known
FEM limitation — second-order (10-node) tetrahedra are the standard
remedy (see `data/FEM_Pipeline_Verification_and_Corrected_Plan (1).md`).

ADR-007 Challenge 4 anticipated the move to CG2 (quadratic) elements
in the FEniCSx pipeline. This ADR formalises the decision to switch
the GNN architecture itself to consume tet10 elements.

## Decisions

**1. All connectivity is tet10 (10 nodes per element).**

The FEniCSx dataset generator exports `Facets` with shape `(E, 10)`.
The H5 parser reads this as `meshio.CellBlock("tetra10", ...)`.
Legacy SFEM files (which had `(E, 4)` connectivity) are dropped
entirely per ADR-006.

**2. B-matrix evaluation at the centroid (ξ = η = ζ = 1/4).**

Unlike tet4 where the B-matrix is constant over the element, tet10
shape function derivatives vary with position. We evaluate at the
centroid for two reasons:

- It produces a single B-matrix per element, preserving the existing
  vectorised `einsum` + `scatter_add` pattern in `physics_bridge.py`.
- The `Δε` MLP in `StressNet` already exists to learn the gap between
  the physics-bridge strain approximation and the true strain. With
  tet10 centroid evaluation, this gap is much smaller than the tet4
  constant-strain error it was originally designed to correct.

Full Gauss-point integration (4 quadrature points per tet10) would be
more accurate but would require restructuring the scatter pattern and
increase compute cost by 4×. This is deferred to a future optimisation
pass if the `Δε` residuals are large during training.

**3. Corner-node shape function derivatives vanish at centroid (and across volume-averaged strain).**

At $L_1 = L_2 = L_3 = L_4 = 1/4$, the derivatives of all four corner-node
shape functions ($N_1–N_4$) are exactly zero:
$$\frac{\partial N_i}{\partial L_i} = 4L_i - 1 = 4(0.25) - 1 = 0$$
Consequently, the corner-node columns (columns 0–11) in $B_{\text{centroid}}$
are strictly zero.

Furthermore, because the strain field $\varepsilon(x,y,z)$ of a quadratic tet
is linear in Cartesian space, the volume integral of any linear function over
a straight-sided tetrahedron is mathematically exact at the centroid:
$$\bar{\varepsilon} = \frac{1}{|K|}\int_K \varepsilon(x)\, dV \equiv \varepsilon(x_{\text{centroid}})$$
This means **any element-averaged (DG0) strain representation — whether computed
via single-point centroid evaluation or 4-point Gauss volume averaging — is
mathematically independent of corner-node displacements.**

**Architectural implications:**
- **Kinematic supervision:** Corner nodes are supervised directly by the
  nodal displacement loss $\mathcal{L}_u$, which operates on all 10 nodes.
- **Physics-bridge supervision:** The deterministic strain $\bar{\varepsilon} = B \cdot u$
  and downstream stress/von-Mises consistency checks evaluate element-averaged
  strain, which is driven by the 6 mid-edge nodes.
- **Future quadrature upgrade:** If element-level physics losses require
  pointwise sensitivity to corner nodes (e.g. at sharp stress concentrations),
  the physics bridge can be upgraded from cell-averaged strain ($E \times 6$)
  to 4 Gauss points ($E \times 4 \times 6$) or nodal strain ($N \times 6$).

**4. Edge extraction uses full tet10 topology (18 edges per element).**

The existing `tetra10` edge table in `edge_extraction.py` connects all
10 nodes with 18 undirected edges per element (vs. 6 for tet4). This
approximately triples the number of GNN edges, which is acceptable
given the improved information flow between mid-edge and corner nodes.

## Files Changed

| File | Change |
|------|--------|
| `graph_builder/element_formulas.py` | Added `_b_matrix_tetra10()` + registry entry |
| `models/physics_bridge.py` | Replaced `_TETRA_DN_DXI` (4×3) with `_TETRA10_DN_DXI` (10×3); updated `_compute_tetra10_strain` |
| `mesh_loader/parsers/h5_parser.py` | `"tetra"` → `"tetra10"`, `(E, 10)` connectivity |
| `graph_builder/graph_builder.py` | `shape[1] == 4` → `shape[1] == 10` |
| `models/meshgraphnet.py` | Docstring: `(E_elem, 4)` → `(E_elem, 10)` |
| `tests/test_element_formulas.py` | Added `TestTetra10BMatrix` test class |
| `tests/test_smoke_meshgraphnet.py` | Updated `elem_conn` to `(E, 10)` |

## Consequences

- The physics bridge produces more accurate per-element strain than
  the tet4 version, reducing the burden on the `Δε` correction MLP.
- Graph edge count increases ~3× compared to tet4. Memory and training
  time will increase, but the 15-layer MPNN remains the bottleneck.
- The tet4 B-matrix (`"tetra"`) is still registered in
  `element_formulas.py` for potential future use (e.g., tet4 meshes
  from other sources), but is not used in the active pipeline.

## Related ADRs

- **ADR-005:** Established deterministic strain via B-matrix (Decision #2)
  and detached stage boundaries (Decision #5). Both carry forward
  unchanged.
- **ADR-006:** Dropped SFEM, committed to FEniCSx. Enables tet10 data.
- **ADR-007 Challenge 4:** Anticipated CG2 downstream work. This ADR
  completes the GNN-side adaptation.
