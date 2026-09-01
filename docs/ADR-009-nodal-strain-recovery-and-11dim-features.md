# ADR-009: Nodal Strain Recovery, 11-Dim Features & Local H5 Cache

**Status:** Accepted
**Date:** 2026-09-01
**Deciders:** Project owner

## Context

Three closely-related changes were made to the model and training
pipeline during the v1.1–v1.4 release cycle. They affect the physics
bridge internals, the dataloader's feature contract, and the training
infrastructure on Google Colab respectively.

---

## Decision 1 — Full Nodal Strain Recovery

### Problem

ADR-008 introduced tet10 elements and noted that the centroid B-matrix
evaluation zeroes out all four corner-node shape function derivatives
(because `dN_i/dL_i = 4L_i − 1 = 0` at `L = 0.25`). This means the
element-averaged strain is driven entirely by the 6 mid-edge nodes —
corner nodes have zero gradient signal from the strain/stress/VM loss
terms, relying solely on the displacement loss `L_u` for supervision.

### Decision

`physics_bridge.py` now evaluates the B-matrix at **all 10 natural
coordinate locations** (one per tet10 node) and scatters each
evaluation back to the corresponding global node via unweighted
`scatter_mean`. This produces a nodal strain field `(N, 6)` where
every node — including corner nodes — has non-zero strain gradients.

The precomputed reference gradient tensor `_DN_REF_ALL` has shape
`(10, 10, 3)` — 10 evaluation points × 10 shape functions × 3
natural coordinates.

### Consequences

- Corner nodes now receive gradient signal from `L_eps`, `L_sigma`,
  and `L_vm` in addition to `L_u`.
- Computational cost increases ~10× per element vs. single centroid
  eval, but remains negligible compared to the 15-layer MPNN.
- The `Δε` correction MLP in `StressNet` still operates — it learns
  the residual between this scatter-averaged nodal strain and the
  FEA ground truth.

---

## Decision 2 — 11-Dimensional Node Feature Vector

### Problem

The original architecture (pre-ADR-007) documented 8-dim node features:
`[x, y, z, is_interior, is_boundary, is_load, hops_fixed, hops_load]`.
The FEniCSx dataloader produces a different feature set with per-node
force components, but `config.yaml` and model defaults still said 8.

### Decision

The canonical node feature vector is now **11 dimensions**:

| Index | Feature | Range |
|-------|---------|-------|
| 0–2 | `x, y, z` | Mesh coordinates |
| 3 | `is_fixed` | Binary (0/1) — mechanically constrained |
| 4 | `is_loaded` | Binary (0/1) — has applied traction |
| 5 | `is_surface` | Binary (0/1) — on domain surface |
| 6 | `hops_to_fixed` | Normalised BFS distance to nearest fixed node |
| 7 | `hops_to_load` | Normalised BFS distance to nearest loaded node |
| 8–10 | `Fx, Fy, Fz` | Per-node applied force components |

### Files Changed

| File | Change |
|------|--------|
| `config.yaml` | `node_in_dim: 8` → `11` |
| `models/encoder.py` | Docstring updated to 11-dim feature list |
| `models/meshgraphnet.py` | Constructor default `node_in_dim=8` → `11` |

---

## Decision 3 — Persistent Local HDF5 Cache for Colab

### Problem

HDF5's internal B-tree navigation performs high-frequency random `pread`
/ `lseek` calls. When reading directly from Google Drive via the FUSE
mount (`/content/drive/...`), these random seeks overwhelm the FUSE
driver, causing kernel-level unmounts:
```
OSError: [Errno 107] Transport endpoint is not connected
```
This crashes training and disconnects the entire Drive mount.

### Decision

`dataloader.py` now copies each H5 file from Drive to a local cache
directory (`/tmp/fem_h5_cache/`) on first access using `shutil.copy2`
(a single sequential stream). Subsequent reads in the same session hit
local SSD at ~GB/s with zero Drive network traffic.

```python
_LOCAL_H5_CACHE = Path("/tmp/fem_h5_cache")

def h5_to_meshdata(file_path, ...):
    local_path = _LOCAL_H5_CACHE / Path(file_path).name
    if not local_path.exists():
        shutil.copy2(str(file_path), str(local_path))
    with h5py.File(str(local_path), "r") as f:
        ...
```

### Consequences

- Epoch 1: downloads files via sequential copy (~50–500ms per file).
- Epochs 2+: reads from cache with zero Drive I/O.
- `/tmp/` is ephemeral VM storage — cleared on Colab session restart.
  No persistent disk usage.
- The cache is keyed by filename (`file_path.name`). If two source
  directories contain files with the same basename but different
  content, only the first-seen version is cached. This is not an issue
  in practice since each H5 file has a unique sample name.

---

## Related ADRs

- **ADR-005:** Established deterministic strain via B-matrix and
  detached stage boundaries. Both carry forward unchanged.
- **ADR-008:** Introduced tet10. Decision 1 here extends its B-matrix
  evaluation from centroid-only to all 10 nodes.
- **ADR-007:** Defined the FEniCSx H5 schema. Decision 2 formalises
  the 11-dim feature vector produced by the dataloader.
