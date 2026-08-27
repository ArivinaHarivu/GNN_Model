# ROADMAP

## Module 1 — Mesh Loading [DONE]
- [x] `core/mesh.py` — Canonical Mesh dataclass
- [x] `core/element_block.py` — Typed ElementBlock dataclass
- [x] `mesh_loader/parsers/base_parser.py` — Abstract base parser
- [x] `mesh_loader/parser_factory.py` — Extension -> parser registry
- [x] `mesh_loader/converter.py` — meshio.Mesh -> core.Mesh
- [x] `mesh_loader/loader.py` — Public API: `load_mesh(path)`
- [x] VTK/VTU parser
- [x] Gmsh MSH parser
- [x] Abaqus INP parser
- [x] H5 parser (legacy SFEM dataset — see ADR-006)
- [x] `validators/mesh_validator.py` — Per-block structural validation
- [x] Full test suite (107 tests passing)

## Module 2 — Graph Construction [DONE]
- [x] `graph_builder/edge_extraction.py` — Element topology -> edge_index
- [x] `graph_builder/feature_extraction.py` — Node (8-dim), edge (4-dim), global (1-dim) features
- [x] `graph_builder/element_formulas.py` — B-matrix registry (tet, tri, quad, hex)
- [x] `graph_builder/strain.py` — Deterministic strain from displacement
- [x] `graph_builder/graph_builder.py` — Mesh -> PyG MeshData orchestrator
- [x] `graph_builder/mesh_data.py` — Custom MeshData(Data) with elem_conn batching
- [x] E2E integration test with real H5 data (Mesh -> PyG Data -> Model -> Loss)

## Module 3 — MeshGraphNet [DONE]
- [x] `models/mlp.py` — Shared MLP block (LayerNorm + ReLU)
- [x] `models/encoder.py` — Node, edge, global encoders (2-layer MLP to hidden_dim=128)
- [x] `models/processor.py` — ProcessorStack (15 MPNN layers, global broadcast via `use_global` flag)
- [x] `models/decoder.py` — Displacement head (h_node -> u_pred)
- [x] `models/physics_bridge.py` — B-matrix strain (torch, vectorized) + VM/SF (differentiable)
- [x] `models/stress_net.py` — Local MP + strain correction MLP + stress MLP
- [x] `models/meshgraphnet.py` — Top-level orchestrator
- [x] `models/loss.py` — Weighted normalized multi-term loss (L_u, L_sigma, L_eps, L_eps_corr, L_vm)
- [x] `models/differentiable_postprocess.py` — Torch-native von Mises + safety factor
- [x] Smoke tests + E2E pipeline test passing
- [x] 3,687,695 trainable parameters

## Module 3b — Training [IN PROGRESS]
- [ ] FEniCSx DataLoader (batched PyG Data from .h5 files)
- [ ] Training script with optimizer, scheduler, gradient clipping
- [ ] Per-structure evaluation script (`tests/eval_per_structure.py`)
- [ ] Training run on FEniCSx synthetic dataset

## Module 4 — Postprocessing [DONE]
- [x] `models/postprocess.py` — Hooke's law, von Mises, safety factor
- [x] `models/differentiable_postprocess.py` — Torch differentiable versions
- [x] Full test suite for postprocessing

## Module 5 — Visualization / UI [NOT STARTED]
- [ ] FastAPI backend
- [ ] React + TypeScript frontend
- [ ] 3D mesh visualization with predicted fields

## Open Constraints (ADR-007)
- FEniCSx dataset generation pipeline must satisfy 6 formal constraints
  (HDF5 schema, P95 scaling cap, SF >= 1.0, CG2 compatibility, linear
  scaling gate, graph diameter monitoring). See `docs/ADR-007`.
- Elongated-bar hypothesis (global broadcast compensates for diameter > 15)
  to be tested empirically post-training.
