# TODO

## Current Focus
- Build FEniCSx DataLoader: iterate over `.h5` files, run through the full
  pipeline (H5Parser -> Converter -> GraphBuilder), produce batched PyG Data
  objects ready for training.
- Integration-test the end-to-end path from `.h5` file to PyG Data object,
  verifying shapes, dtypes, and target attachment.
- Write training script with FEniCSx DataLoader.
- Per-structure evaluation: measure model accuracy grouped by geometry shape
  (see `tests/eval_per_structure.py`).

## Open Questions (Blocking Decisions)
- FEniCSx HDF5 schema: finalized in ADR-007 but generator not yet built.
  Need to verify the generator outputs match the schema before integration.
- CG2 downstream work: timing pilot (~30 samples) needed before committing
  to full 3,000-5,000 sample generation run. See ADR-007 Challenge 4.

## Recently Completed
- [x] Module 3: MeshGraphNet (encoder, processor, decoder, stress_net,
      physics_bridge, loss) — all implemented and smoke-tested
- [x] E2E pipeline verified: .h5 -> Mesh -> Graph -> Model -> Loss -> Backward
- [x] config.yaml created with all hyperparameters
- [x] ADR-006 superseded: SFEM dropped, FEniCSx is exclusive training dataset
- [x] ADR-007: FEniCSx pipeline constraints formally captured
- [x] H5Parser for SFEM `.h5` files (h5_parser.py) — legacy, retained for now
- [x] H5 registration in ParserFactory
- [x] Converter generalized for BCs, loads, targets from point_data
- [x] Feature extraction with 8-dim node features (coords + flags + hop features)
- [x] Fixed boundary condition column bug (Fixed_Facet col 0 only)
- [x] Fixed Voigt ordering mismatch in h5_parser (now matches postprocess.py)
- [x] Physics coherence test: confirmed SFEM fields are incoherent (ADR-006)
- [x] Dataset analysis: 48,803 samples, geometry variety, balanced loads
- [x] Documentation overhaul: ARCHITECTURE, PROJECT_CONTEXT, ADR-006, ADR-007

## Legacy Done
- [x] ParserFactory, VTK/MSH/INP parsers
- [x] Converter with typed ElementBlocks (ADR-004), materials from both
      gmsh:physical and cell_sets
- [x] MeshValidator (per-block validation, wired into load_mesh)
- [x] Unit + end-to-end tests for mesh-loading pipeline (107 tests)
- [x] GraphBuilder, edge extraction, feature extraction, element formulas
- [x] Strain computation (B-matrix, deterministic, no learned params)
- [x] Postprocessing: Hooke's law, von Mises, safety factor
