# ADR-004: Store Mesh Elements as Typed Blocks, Not a Single Merged Array

**Status:** Accepted
**Date:** 2026-07-11
**Deciders:** Project owner

## Context

`converter.py` originally merged all `meshio` cell blocks into a single
`Mesh.elements` NumPy array via `np.vstack`. This breaks (or silently
corrupts data) whenever a mesh contains element types with different
node counts per element -- e.g. a shell mesh mixing `triangle` (3 nodes)
and `quad` (4 nodes) elements, which is common in real Abaqus/Gmsh/VTK
output.

## Decision

`Mesh.elements` is a list of `ElementBlock` objects, each holding one
element type's connectivity and material tags:

```python
@dataclass
class ElementBlock:
    element_type: str
    connectivity: np.ndarray   # shape (num_elements_of_type, nodes_per_element)
    material_ids: Optional[np.ndarray]
```

The Converter groups meshio cell blocks by type and produces one
`ElementBlock` per recognized analysis type, no merging across types.
Non-analysis blocks (`vertex`, `line`) are excluded.

## Consequences

- `Mesh.elements: List[ElementBlock]` replaces a single `np.ndarray`.
  `Mesh.materials` as a top-level field is removed; materials now live
  per-block.
- The Graph Builder implements one edge-extraction rule per element
  type (bounded, explicit set: triangle, quad, tetra, hexahedron,
  wedge, pyramid).
- Once the Graph Builder produces a PyTorch Geometric `Data` object,
  element-type heterogeneity is fully resolved -- the Validator,
  Preprocessor, and everything from the GNN onward never need to know
  an element was a triangle vs. a quad.
- The Mesh Validator validates per-block: connectivity indices in
  range, node count matches the element type, no degenerate elements.

## Action Items
1. [x] `core/mesh.py` + `core/element_block.py`.
2. [x] `mesh_loader/converter.py` builds typed blocks instead of merging.
3. [x] `validators/mesh_validator.py` validates per element type.
4. [ ] Graph Builder: per-element-type edge-extraction table.
