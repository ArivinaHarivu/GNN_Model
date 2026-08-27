# Concepts Learned

Running glossary of principles/patterns taught during code reviews. One line each — name, where you saw it, why it mattered. This is what makes learning cumulative across sessions instead of resetting every chat.

## Format
- **[Pattern/Principle name]** — seen in: [file/context] — why it mattered: [one line]

## Entries

- **Strategy pattern** — seen in: `parser_factory.py` format dispatch — why it mattered: swap parsing algorithms (VTK/INP/MSH/H5) without touching the caller; adding a new format is one class + one registry entry.

- **Registry pattern** — seen in: `parser_factory.py` `_PARSER_REGISTRY`, `element_formulas.py` `_B_MATRIX_REGISTRY` — why it mattered: centralizes the mapping from a key (extension, element type) to a handler, making the system open for extension without modifying existing code (Open-Closed Principle).

- **Adapter pattern** — seen in: `converter.py` — why it mattered: meshio.Mesh is the external library's model, core.Mesh is ours. The converter translates between them so the rest of the codebase never depends on meshio's data layout.

- **Multi-hot vs one-hot encoding** — seen in: `feature_extraction.py` node type flags — why it mattered: one-hot forces mutual exclusivity (a node can only be ONE of interior/boundary/load), which silently drops physics when a node is both constrained AND loaded. Multi-hot preserves all independent physical properties.

- **Voigt notation consistency** — seen in: `h5_parser.py`, `postprocess.py`, `element_formulas.py` — why it mattered: there is no universal standard for the order of shear components in the 6-component Voigt vector. A mismatch between data ingestion and physics computation silently scrambles stress components — the model trains fine but learns garbage.

- **meshio point_data length constraint** — seen in: `h5_parser.py` initial implementation — why it mattered: meshio enforces `len(value) == num_points` for all point_data entries. Storing a scalar (like load class) in point_data causes a `TypeError`. Use `field_data` for scalars/strings.

- **Column semantics matter, not just shapes** — seen in: `h5_parser.py` Fixed_Facet handling — why it mattered: a `(N, 2)` array looks like "2D boundary conditions" but column 0 means "is mechanically fixed" while column 1 means "is on surface." Blindly treating both columns as BCs flagged ~25% of free nodes as constrained, which would have completely polluted the training data.

- **Physics coherence validation** — seen in: SFEM dataset analysis (ADR-006) — why it mattered: just because a dataset stores both displacement and stress doesn't mean they are from the same simulation state. Aggregated/statistical datasets can have fields that violate basic constitutive laws when combined. Always verify B·u → ε → σ matches stored σ before building a physics-informed pipeline on a new dataset.

- **Detached training (stop-gradient)** — seen in: ADR-005 decision #5 — why it mattered: when chaining deterministic physics (strain from displacement) with a learned model (stress from strain), letting the downstream stress loss backprop through the B-matrix into the displacement predictor distorts the kinematic prediction. Detaching the strain tensor at the stage boundary keeps each head's gradients clean.

- **Dependency Inversion Principle** — seen in: project-wide architecture — why it mattered: `core/` depends on nothing. `mesh_loader/` depends on `core/`. `graph_builder/` depends on `core/`. High-level policy modules (GNN, postprocessing) never depend on low-level I/O details (parsers). This means swapping datasets or file formats requires zero changes to the model code.
 
- **Linear exactness & corner-node insensitivity of cell-averaged Tet10 strain** — seen in: `element_formulas.py` (`_b_matrix_tetra10`), `ADR-008` — why it mattered: corner shape function derivatives vanish at the barycentric centroid ($4L_i - 1 = 0$ at $L_i = 1/4$). Because quadratic tet strain is linear, volume-averaged strain is exact at the centroid, making any single-value element-average (DG0) strain mathematically independent of corner node displacements. Corner nodes remain supervised by the kinematic loss $\mathcal{L}_u$, while element physics checks operate on mid-edge driven element averages.

- **Memento pattern & Zero-I/O Resumable Sampling** — seen in: `trainer.py` and `dataloader.py` (`ResumableBatchSampler`) — why it mattered: in cloud training environments (Colab/SLURM/Spot GPUs), interruptions are frequent. Encapsulating the full trainer snapshot (weights, Adam moments, loss balancer EMAs, in-epoch accumulators, and RNG states) paired with index-level batch slicing enables instantaneous restart from the exact batch without re-reading or re-processing completed samples from disk.

- **Worker-Process Isolation & Sample-Level RNG Determinism (`SeedSequence`)** — seen in: `dataloader.py` (`sample_generator`) — why it mattered: PyTorch worker processes are isolated and prefetch asynchronously. Global RNG states cannot be synchronized across worker crashes or hardware changes (`num_workers`). Formulating per-sample augmentations as a pure, deterministic function $f(\text{seed}, \text{epoch}, \text{sample\_id})$ guarantees bit-for-bit reproducibility across interrupted and resumed runs.



