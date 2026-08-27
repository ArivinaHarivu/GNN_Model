# ARCHITECTURE

## High-Level Pipeline

```
Mesh File (.vtk/.vtu/.msh/.inp/.h5)
       ↓
  ParserFactory          ← selects parser by file extension
       ↓
  Parser                 ← format-specific: reads file → meshio.Mesh
       ↓
  Converter              ← meshio.Mesh → canonical core.Mesh
       ↓                    (extracts BCs, loads, targets, metadata)
  MeshValidator          ← per-block structural validation
       ↓
  GraphBuilder           ← Mesh → PyG Data object
       │
       ├─ EdgeExtraction     ← element topology → edge_index
       ├─ FeatureExtraction  ← coords + BCs + loads → node/edge/global features
       └─ ElementFormulas    ← B-matrix registry for strain computation
       ↓
  MeshGraphNet           ← GNN: encoder → processor → decoder
       ↓
  PostProcess            ← stress → von Mises, safety factor (exact formulas)
       ↓
  Visualization / UI
```

## Module Responsibilities

### `core/` — Domain Model (Framework-Independent)
| File | Responsibility |
|------|---------------|
| `mesh.py` | Canonical `Mesh` dataclass: coordinates, typed element blocks, BCs, loads, metadata |
| `element_block.py` | `ElementBlock` dataclass: one element type's connectivity + material IDs |

**Key invariant:** Nothing in `core/` imports PyTorch, PyG, or any ML library.
The `Mesh` is a pure NumPy engineering object.

### `mesh_loader/` — File Ingestion
| File | Responsibility |
|------|---------------|
| `loader.py` | Public API: `load_mesh(path) → Mesh`. Orchestrates parse → convert → validate |
| `parser_factory.py` | Maps file extensions to parser classes. Registry pattern (ADR-002) |
| `converter.py` | `meshio.Mesh → core.Mesh`. Extracts coordinates, typed element blocks, BCs, loads, targets, metadata. Format-agnostic (ADR-001) |
| `exceptions.py` | `UnsupportedFormatError` |

### `mesh_loader/parsers/` — Format-Specific Readers
| File | Responsibility |
|------|---------------|
| `base_parser.py` | Abstract base class with `parse(path) → meshio.Mesh` |
| `vtk_parser.py` | VTK/VTU files via meshio |
| `msh_parser.py` | Gmsh MSH files via meshio |
| `inp_parser.py` | Abaqus INP files via meshio |
| `h5_parser.py` | HDF5 files (legacy SFEM reader -- see ADR-006. Will be extended for FEniCSx per ADR-007). Extracts geometry, BCs (column 0 only), displacement, stress (Voigt), von Mises, load magnitude |

**Pattern: Strategy (GoF).** Each parser is a concrete strategy. `ParserFactory` is the context that selects one based on the file extension. Adding a new format = one new parser class + one registry entry.

### `validators/` — Structural Validation
| File | Responsibility |
|------|---------------|
| `mesh_validator.py` | Per-block validation: connectivity in range, correct node count per element type, no degenerate elements |
| `exceptions.py` | `MeshValidationError` |

### `graph_builder/` — Mesh → Graph Conversion
| File | Responsibility |
|------|---------------|
| `graph_builder.py` | Orchestrator: `Mesh -> MeshData`. Calls edge extraction, feature extraction, attaches targets |
| `mesh_data.py` | `MeshData(Data)` subclass with custom `__inc__` for `elem_conn` batching across graphs |
| `edge_extraction.py` | Element topology -> undirected `edge_index`. Per-element-type dispatch (triangle->3 edges, tetra->6 edges, etc.) |
| `feature_extraction.py` | Builds node features `[x, y, z, is_interior, is_boundary, is_load, hops_to_fixed, hops_to_load]` (8-dim), edge features `[dx, dy, dz, length]` (4-dim), global features `[total_load_magnitude]` (1-dim) |
| `element_formulas.py` | B-matrix registry: shape-function derivatives per element type (triangle, quad, tetra, hexahedron). Used for deterministic strain computation |
| `strain.py` | Computes strain from displacement via B-matrices. No learned parameters (ADR-005 decision #2) |

### `models/` -- GNN & Physics
| File | Responsibility |
|------|---------------|
| `mlp.py` | Shared MLP block: LayerNorm + ReLU. Reused across all components |
| `encoder.py` | Node, edge, global encoders (2-layer MLP, input -> hidden_dim=128) |
| `processor.py` | `ProcessorStack`: 15 MPNN layers with edge update -> node update -> global update -> residual. `use_global` flag for global broadcast |
| `decoder.py` | Displacement head (h_node -> u_pred, shape N x 3) |
| `physics_bridge.py` | Zero-parameter module: B-matrix strain (vectorized torch) + differentiable VM/SF. Detaches u_pred to cut gradient flow (ADR-005 #5) |
| `stress_net.py` | Consumes eps_physics (detached) + h_node. Local MP (3 layers) + strain correction MLP (delta_eps) + stress MLP -> sigma_pred |
| `meshgraphnet.py` | Top-level orchestrator: encoder -> processor -> decoder -> physics_bridge -> stress_net -> VM/SF |
| `loss.py` | Weighted normalized multi-term loss: L_u, L_sigma, L_eps, L_eps_corr (delta_eps penalty), L_vm |
| `differentiable_postprocess.py` | Torch-native `von_mises_torch()`, `safety_factor_torch()` for gradient flow |
| `postprocess.py` | Pure analytical functions: `hookes_law()`, `von_mises_stress()`, `safety_factor()`. Not `nn.Module`s (ADR-005 decision #3) |

## Data Flow Through the Converter

The `converter.py` is the critical adapter between format-specific parsers and
the format-agnostic core domain. Here is what it extracts and where it puts it:

```
meshio.Mesh
  .points                    → Mesh.coordinates
  .cells (CellBlocks)        → Mesh.elements (List[ElementBlock])
                                - filters out non-analysis types (vertex, line)
                                - groups by element type
  .cell_data["gmsh:physical"] → ElementBlock.material_ids (if present)
  .cell_sets                  → ElementBlock.material_ids (fallback)
  .point_data["boundary_conditions"] → Mesh.boundary_conditions
  .point_data["loads"]               → Mesh.loads
  .point_data["displacement"]        ↘
  .point_data["stress"]               → Mesh.mesh_metadata["targets"]
  .point_data["von_mises"]           ↗
  .field_data["total_load_magnitude"] → Mesh.mesh_metadata["total_load_magnitude"]
```

## Node Feature Encoding

Node features are `(N, 8)` with columns:
`[x, y, z, is_interior, is_boundary, is_load, hops_to_nearest_fixed, hops_to_nearest_load]`

Columns 3-5 are **multi-hot** flags, not mutually exclusive:
- `is_boundary` = node has a Dirichlet constraint (displacement = 0 on some DOF)
- `is_load` = node has a non-zero applied force vector
- `is_interior` = `NOT is_boundary` (all unconstrained nodes, including free surface nodes)

Columns 6-7 are **BFS hop distances** (computed via `compute_hop_features`):
- `hops_to_nearest_fixed` = shortest graph distance to the nearest boundary-constrained node
- `hops_to_nearest_load` = shortest graph distance to the nearest loaded node

These hop features give each node a sense of its structural role relative to
constraints and loads, supplementing the global broadcast mechanism.

**Important nuance:** `is_interior` does NOT mean "geometrically interior to the volume."
A node sitting on the free surface of a tetrahedron mesh, but with no mechanical constraint,
will be flagged `[1, 0, 0]` (interior). This is physically correct -- it participates in
standard equilibrium equations -- but an architecture that needs to distinguish free-surface
nodes from true interior nodes would require a 4th flag. See `feature_extraction.py`.

## Voigt Notation Convention

**Project-wide Voigt order: `[σxx, σyy, σzz, σxy, σyz, σxz]`**

This order is used consistently in:
- `h5_parser.py` → `_stress_tensor_to_voigt()`
- `element_formulas.py` → B-matrix strain output
- `postprocess.py` → `hookes_law()`, `von_mises_stress()`

Violating this order will cause silent, catastrophic misalignment between
the physics-informed strain→stress pipeline and the target data.

## Dependency Direction

```
core/          ← depends on nothing (pure domain)
  ↑
mesh_loader/   ← depends on core, meshio
  ↑
validators/    ← depends on core
  ↑
graph_builder/ ← depends on core, numpy; torch only in graph_builder.py
  ↑
models/        ← depends on core, numpy, torch
```

No module may depend on a module below it in this stack.
`core/` never imports from `mesh_loader/`, `graph_builder/`, or `models/`.
