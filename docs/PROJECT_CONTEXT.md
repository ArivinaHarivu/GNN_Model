# PROJECT_CONTEXT.md

## GNN-Powered Engineering Analysis Tool

### Vision
Build a modular, production-grade engineering analysis platform that converts
industrial FEM meshes into graph representations and performs AI-assisted
structural analysis using Graph Neural Networks (specifically MeshGraphNet).

### What This Project Does
Given a finite element mesh of a mechanical part (with boundary conditions and loads),
this system:
1. Parses the mesh from any supported format into a canonical representation
2. Converts the mesh into a graph suitable for GNN processing
3. Trains/runs a GNN to predict structural response fields (displacement, stress)
4. Post-processes predictions into engineering quantities (von Mises, safety factor)

### Technology Stack
- **Language:** Python 3.12+
- **ML Framework:** PyTorch + PyTorch Geometric
- **Mesh I/O:** meshio (bridge library for VTK/MSH/INP), h5py (for HDF5 files)
- **Numerics:** NumPy (all pre-graph processing is NumPy, not torch)
- **Testing:** pytest (107+ tests as of 2026-08)
- **Planned Backend:** FastAPI
- **Planned Frontend:** React + TypeScript
- **Config:** YAML
- **Style:** PEP8, type hints, NumPy docstrings

### Supported Mesh Formats
| Format | Extension | Parser | Notes |
|--------|-----------|--------|-------|
| VTK/VTU | `.vtk`, `.vtu` | `VTKParser` | Via meshio |
| Gmsh | `.msh` | `MSHParser` | Via meshio |
| Abaqus | `.inp` | `INPParser` | Via meshio |
| HDF5 | `.h5` | `H5Parser` | Custom reader (supports FEniCSx + legacy SFEM) |

### Datasets

#### FEniCSx Synthetic (Primary Training Dataset)
- **Source:** Custom FEniCSx pipeline (see ADR-006, ADR-007)
- **Solver:** FEniCSx with CG2 (quadratic) tetrahedra, corner-node export
- **Material:** Steel: E=210 GPa, nu=0.3, sigma_yield=420 MPa (Domex 420MC / Eurocode 3)
- **Loads:** Surface tractions only (point loads banned). Exact linear scaling across magnitudes.
- **Schema:** Per-sample `.h5` with displacement, strain (Voigt, 6-component), full stress tensor, von Mises
- **Coherence:** `u` and `sigma` from the same single FEniCSx solve -- physics cascade (ADR-005) is valid
- **Constraints:** SF >= 1.0 (strictly elastic), delta/L < 5% (geometric linearity), P95 scaling with peak cap. See ADR-007 for full specification.

#### SFEM (Historical -- No Longer Used for Training)
- **Source:** `cmudrc/SFEM` on Hugging Face (CMU Design Research Collective)
- **Status:** Dropped per ADR-006. Displacement and stress fields are from
  different Monte Carlo realizations (50-180x von Mises mismatch). Cannot be
  used for physics-cascade training or validation.
- **Parser retained:** `h5_parser.py` remains in codebase for historical reference
  and potential data exploration. Not on the critical path.
- **Documentation:** See `docs/DATASET-SFEM.md` for the full historical record.

### Core Principles
1. **Engineering first, AI second.** The canonical `Mesh` object is framework-independent.
   All physics computations (strain, von Mises, safety factor) are pure NumPy functions.
2. **Single responsibility.** ParserFactory only selects. Parsers only convert files into meshio.
   Converter only translates meshio to canonical Mesh. GraphBuilder only builds graphs.
3. **GNN never reads mesh files.** The graph is the GNN's world.
4. **Explicit imports for core domain models** (`from core.mesh import Mesh`).
5. **Typed element blocks.** Mixed-element meshes are first-class (ADR-004).
6. **Deterministic physics where possible.** Strain from B-matrix, von Mises from formula.
   Only stress requires a learned model (ADR-005).

### AI Assistant Rules
- Read `ARCHITECTURE.md` and this document before generating code.
- Read existing ADRs before proposing architecture changes.
- Never change architecture without explaining benefit + risk and getting approval.
- Never rewrite existing modules unless requested.
- State assumptions explicitly.
- Produce production-quality, modular code with type hints and docstrings.
- Preserve backward compatibility whenever practical.
- Check `TODO.md` and `ROADMAP.md` for current focus before assuming what's "next."
- Use the Voigt order `[xx, yy, zz, xy, yz, xz]` for all stress/strain arrays.
