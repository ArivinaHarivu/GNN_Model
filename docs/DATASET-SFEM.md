# SFEM Dataset Reference

> **HISTORICAL REFERENCE ONLY.** SFEM is no longer the training dataset.
> It was dropped per ADR-006 (superseded 2026-08-07) due to incoherent
> displacement/stress fields. The project now trains exclusively on
> FEniCSx synthetic data (see ADR-007). This document is retained as a
> record of the dataset analysis and the H5 file format for the legacy
> parser.

## Source
- **Repository:** `cmudrc/SFEM` on Hugging Face
- **Creator:** CMU Design Research Collective
- **Simulation tool:** FEniCSx (finite element solver)
- **File format:** HDF5 (`.h5`)

## Dataset Size

| Split | Files | Avg Nodes | Avg Elements |
|-------|-------|-----------|-------------|
| Train | 41,480 | ~583 | ~1,704 |
| Val | 7,323 | ~601 | ~1,780 |

**Total:** 48,803 samples.

## File Layout

Each `.h5` file contains one sample. Local paths:
- Train: `data/raw/Train/raw/train/*.h5`
- Val: `data/raw/val/*.h5`

### Naming Convention
```
{shape_id}_{load_case_id}_final_{magnitude}.h5
```
Example: `00000_001_final_large_Load.h5`
- `00000` = unique geometry/shape ID
- `001` = load-case identifier (where/how force was applied)
- `large_Load` = magnitude class

There is exactly **one file per (shape_id, load_case_id, magnitude)** triplet.
Each shape_id × load_case_id combination appears 3 times (once per magnitude).

## HDF5 Internal Structure

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `Vertices` | `(N, 3)` | float64 | Node coordinates |
| `Facets` | `(E, 4)` | int32 | Tetrahedral connectivity (0-based) |
| `Fixed_Facet` | `(N, 2)` | int64 | Boundary condition flags (see below) |
| `Load_Class` | `(1,)` | bytes | `"small_Load"` / `"medium_Load"` / `"large_Load"` |
| `u` | `(N, 3)` | float64 | Displacement field (FEA solution) |
| `StressTensor` | `(N, 3, 3)` | float64 | Full symmetric stress tensor |
| `VonMises` | `(N, 1)` | float64 | Von Mises equivalent stress |
| `Cell_Faces` | `(F, 3)` | int32 | Surface triangulation (not used by pipeline) |

## Fixed_Facet Column Semantics

`Fixed_Facet` has shape `(N, 2)`. The two columns encode **different** things:

| Column | Meaning | Values | Role |
|--------|---------|--------|------|
| 0 | **Is mechanically fixed** (Dirichlet BC) | 0 = free, 1 = clamped | Mechanical constraint: displacement = 0 |
| 1 | **Is on geometric surface** | 0 = interior, 1 = surface | Geometric property: node lies on a mesh face |

**Only column 0 is a boundary condition.** Column 1 is purely geometric.

Observed value combinations across nodes:
| Col 0 | Col 1 | Physical Meaning | % of Nodes (typical) |
|-------|-------|-----------------|---------------------|
| 0 | 0 | Interior node, unconstrained | ~60-70% |
| 0 | 1 | Surface node, unconstrained (free surface) | ~15-25% |
| 1 | 0 | Fixed node, interior (rare, e.g. embedded constraint) | ~1-5% |
| 1 | 1 | Fixed node on surface (typical clamped face) | ~10-15% |

**⚠ Bug caught:** Initially both columns were passed as BCs, causing free
surface nodes `[0, 1]` to be flagged as constrained. Fixed in `h5_parser.py`
to extract only column 0. See `h5_parser.py` line 104.

## Load Conditions

| Load_Class | Magnitude (N) | Fraction of Dataset |
|-----------|---------------|-------------------|
| `small_Load` | 200 | 33.3% |
| `medium_Load` | 2,000 | 33.3% |
| `large_Load` | 20,000 | 33.3% |

**What is NOT stored:** Per-node load vectors are absent. The `.h5` files
contain no information about which nodes the force was applied to, or in
what direction. Only the scalar magnitude is recoverable from `Load_Class`.

This magnitude is passed to the GNN as the `total_load_magnitude` global feature.

## Mesh Statistics

- **Node count range:** 92 – 1,443 (train), 117 – 1,000 (val)
- **Element count range:** 140 – 5,727 (train), 204 – 3,588 (val)
- **Element type:** Exclusively linear tetrahedra (`tetra`, 4 nodes per element)
- **Geometry variety:** Truly distinct shapes across shape IDs (different
  bounding boxes, different node/element counts). NOT parametric variations
  of one part.

## ⚠ Physics Coherence Issue (ADR-006)

**The displacement and stress fields in these files are NOT from the same
physical simulation state.** They appear to be independently aggregated
statistics (e.g., median or max) across multiple Monte Carlo load realizations.

**Evidence:**
- Computing strain from the stored displacement via B-matrices and applying
  Hooke's law produces von Mises values that are 50–180× off from stored values.
- Shear strain components have opposite signs to corresponding stored shear
  stresses, which is physically impossible for a single coherent elastic state.
- The scaling factor between computed and stored VM is not constant, ruling
  out a simple material parameter mismatch.

**Consequence:** SFEM can be used for **direct supervised regression**
(predict stress or displacement as black-box targets) but **NOT for training
or validating the physics-informed cascade** (displacement → B-matrix → strain
→ Hooke's law → stress).

See `docs/ADR-006-sfem-aggregated-fields.md` for the full analysis.

## How the Pipeline Processes SFEM Files

```
.h5 file
  → H5Parser.parse()           reads HDF5, packs into meshio.Mesh
     - Vertices → points
     - Facets → CellBlock("tetra", ...)
     - Fixed_Facet[:, 0] → point_data["boundary_conditions"]
     - u → point_data["displacement"]
     - StressTensor → Voigt → point_data["stress"]
     - VonMises → squeeze → point_data["von_mises"]
     - Load_Class → lookup → field_data["total_load_magnitude"]
  → Converter.convert()        meshio.Mesh → core.Mesh
     - extracts BCs, targets, load magnitude into Mesh.mesh_metadata
  → GraphBuilder.build()       core.Mesh → PyG Data
      - node features: [x, y, z, is_interior, is_boundary, is_load]
      - edge features: [dx, dy, dz, length]
      - global features: [total_load_magnitude]
      - targets: y_displacement, y_stress, y_von_mises
```

> **Note:** The current pipeline (post Module 3) uses 8-dim node features
> `[x, y, z, is_interior, is_boundary, is_load, hops_to_fixed, hops_to_load]`.
> The 6-dim format shown above reflects the state at the time SFEM was active.
