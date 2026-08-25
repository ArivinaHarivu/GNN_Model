# Known Bugs

Track known issues here instead of losing them in chat history.

## [FIXED] H5 boundary condition column mismatch
- **Severity:** Critical
- **Where:** `mesh_loader/parsers/h5_parser.py`
- **Symptom:** ~25% of free (unconstrained) surface nodes were flagged as
  mechanically constrained, because both columns of `Fixed_Facet` were
  passed as boundary conditions. Column 1 is geometric surface membership,
  not a mechanical constraint.
- **Fix:** Extract only column 0: `fixed_facet[:, 0:1]` (line 104).
- **Status:** fixed (2026-07-28)

## [FIXED] Voigt ordering mismatch between h5_parser and postprocess
- **Severity:** Critical
- **Where:** `mesh_loader/parsers/h5_parser.py` `_stress_tensor_to_voigt()`
- **Symptom:** Shear stress components were in the wrong order (`[xx, yy, zz, yz, xz, xy]`)
  compared to the project standard (`[xx, yy, zz, xy, yz, xz]`). Would cause the
  GNN to learn σxy when the loss function scores it against σyz.
- **Fix:** Reordered column_stack to match `[xx, yy, zz, xy, yz, xz]`.
- **Status:** fixed (2026-07-31)

## [FIXED] Physics force computation used max instead of sum
- **Severity:** High
- **Where:** `graph_builder/feature_extraction.py` `extract_global_features()`
- **Symptom:** Total load magnitude was computed as max of L2 norms instead of sum.
  For meshes with a single loaded node this was fine, but for distributed loads
  it would undercount the total applied force.
- **Fix:** Changed to `np.linalg.norm(mesh.loads, axis=1).sum()`.
- **Status:** fixed (2026-07-28)

## [FIXED] torch.tensor memory bloat
- **Severity:** Medium
- **Where:** `graph_builder/graph_builder.py`
- **Symptom:** Using `torch.tensor(numpy_array)` always copies data.
  For large meshes this doubles memory usage unnecessarily.
- **Fix:** Replaced with `torch.as_tensor()` which shares memory when possible.
- **Status:** fixed (2026-07-28)

## [FIXED] Missing reaction_force in target keys
- **Severity:** Medium
- **Where:** `mesh_loader/converter.py`
- **Symptom:** `_TARGET_KEYS` list did not include `"reaction_force"`, so
  if a parser stored reaction forces in point_data they would be silently dropped.
- **Fix:** Added `"reaction_force"` to `_TARGET_KEYS`.
- **Status:** fixed (2026-07-28)

## [KNOWN] SFEM displacement and stress are incoherent
- **Severity:** High (blocks physics cascade training)
- **Where:** SFEM dataset (external, not a code bug)
- **Symptom:** Computing strain from stored displacement and applying Hooke's law
  produces von Mises values 50-180× off from stored values, with sign-flipped
  shear components. The two fields are from different Monte Carlo realizations.
- **Impact:** Cannot train the ADR-005 physics-informed cascade (Decoder B)
  against SFEM data. Must use a different dataset for cascade validation.
- **Status:** documented (ADR-006), awaiting dataset decision
