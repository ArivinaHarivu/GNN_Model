# ADR-006: SFEM Dataset Dropped — Replaced by Synthetic FEniCSx Dataset

**Status:** Superseded  
**Date (original):** 2026-08-01  
**Date (superseded):** 2026-08-07  
**Deciders:** Project owner

## Original Decision (now void)

ADR-006 previously documented that the SFEM dataset (`cmudrc/SFEM` on Hugging Face)
could not be used for physics-cascade training because its displacement and stress
fields came from different Monte Carlo realizations (50–180× von Mises mismatch,
shear sign flips). It was retained for black-box regression only.

## New Decision

**SFEM is dropped entirely.** The project will train exclusively on a
**synthetic dataset generated via FEniCSx**, as specified in
`data/FEM_Pipeline_Verification_and_Corrected_Plan (1).md`.

### Why SFEM is dropped (not just demoted)

- The physics-cascade pipeline (`u → ε → σ → VM → SF`) is the core architectural
  bet of this project (ADR-005). A dataset that cannot supply coherent `(u, σ)`
  pairs has no role in training or validation of any part of this pipeline.
- Maintaining SFEM parsers, converters, and tests for a black-box benchmark adds
  maintenance surface with no return — the synthetic dataset will cover the same
  geometry diversity with guaranteed physical coherence.

### Synthetic dataset properties (summary)

| Property | Value |
|---|---|
| Solver | FEniCSx |
| Material | Steel: E=210 GPa, ν=0.3, σ_yield=420 MPa (Domex 420MC / Eurocode 3) |
| Elements | CG2 quadratic tetrahedra (solved), corner nodes only exported → `(E, 4)` schema |
| Loads | Surface tractions only — point loads banned |
| Load scaling | 95th-percentile von Mises denominator; exact linear scaling across magnitudes |
| Coherence | `u` and `σ` are from the same single FEniCSx solve — physics cascade is valid |

Full specification: `data/FEM_Pipeline_Verification_and_Corrected_Plan (1).md`

## Consequences

- `mesh_loader/parsers/h5_parser.py` and its tests remain in the codebase for now
  but are no longer on the critical path. They may be removed in a future cleanup ADR.
- `docs/DATASET-SFEM.md` is retained as a historical record only.
- ADR-005 is fully unblocked: the physics cascade can now be trained and validated.
- The `max_graph_diameter_warning` threshold in the dataset generator config must be
  derived from the GNN's actual message-passing depth (see ADR-007 when written).

## Open Questions

None. SFEM questions from the original ADR-006 are closed by the decision to drop it.
