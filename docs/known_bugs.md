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

## [FIXED] Unnormalised L_eps_corr starved all other loss terms under adaptive weighting
- **Severity:** Critical
- **Where:** `models/loss.py` (`L_eps_corr` term) interacting with
  `gnn_bridge/trainer.py`'s `AdaptiveLossBalancer`
- **Symptom:** `L_eps_corr = mean(delta_eps**2)` was left unnormalised
  (~1e-8 in magnitude, since strain ~1e-4) while every other loss term
  is normalised to ~1.0. `AdaptiveLossBalancer` weights each term as
  `1/(ema+eps)`, so `L_eps_corr` received a weight of ~5.0 while
  `L_u`, `L_sigma`, `L_eps`, `L_vm` were crushed to ~1e-7 each —
  effectively zero gradient signal for displacement/stress/von Mises.
  Two hours of training only minimized `delta_eps` toward 0 and learned
  nothing else.
- **Fix:** `L_eps_corr` is now divided by `_std_eps ** 2` in `loss.py`
  so it enters the (adaptive or static) weighting on the same ~1.0
  scale as the other terms.
- **Status:** fixed (2026-08-27)

## [KNOWN] SFEM displacement and stress are incoherent
- **Severity:** High (blocks physics cascade training)
- **Where:** SFEM dataset (external, not a code bug)
- **Symptom:** Computing strain from stored displacement and applying Hooke's law
  produces von Mises values 50-180× off from stored values, with sign-flipped
  shear components. The two fields are from different Monte Carlo realizations.
- **Impact:** Cannot train the ADR-005 physics-informed cascade (Decoder B)
  against SFEM data. Must use a different dataset for cascade validation.
- **Status:** documented (ADR-006), awaiting dataset decision

## [OPEN] Silent loss deactivation when target keys are missing
- **Severity:** Medium
- **Where:** `gnn_bridge/trainer.py` → `_extract_targets()`, `models/loss.py`
- **Symptom:** If an H5 file is missing a target field (e.g. no `StressVoigt`),
  `_extract_targets()` simply doesn't add `"sigma"` to the targets dict.
  `loss.py` then skips the corresponding MSE term (returns 0.0) with **no
  warning or error**. Training appears to run normally but entire loss
  branches (stress, strain, von Mises) may be silently dead.
- **Suggested fix:** At the start of training (first batch), log which
  target keys are present and which loss terms are active. Optionally
  raise a warning if a weighted loss term has no corresponding target.
- **Status:** open

## [OPEN] ReduceLROnPlateau may trigger during LR warmup
- **Severity:** Medium
- **Where:** `gnn_bridge/trainer.py` — scheduler patience vs warmup interaction
- **Symptom:** The `ReduceLROnPlateau` scheduler starts counting patience
  from step 0, including during the warmup phase (first 400 steps by
  default). During warmup, LR is intentionally tiny (1e-6 → 1e-3), so
  validation loss will naturally plateau or appear "stuck." If the
  scheduler's patience (in epochs) is short enough, it can trigger a
  premature LR reduction *before* the model has even reached the target
  learning rate.
- **Suggested fix:** Either disable `ReduceLROnPlateau` steps during
  warmup (skip `scheduler.step()` calls while `global_step < warmup_steps`),
  or set patience high enough that warmup completes before the first
  patience window closes.
- **Status:** open
