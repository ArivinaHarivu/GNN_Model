"""
smoke_test_vtk.py

End-to-end smoke test: VTK file → load_mesh → GraphBuilder.build
Prints shape of every tensor in the resulting PyG Data object.
Run from the project root:
    python tests/smoke_test_vtk.py
"""

import sys
import pathlib

# Ensure project root is on the path when run directly
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mesh_loader.loader import load_mesh
from graph_builder.graph_builder import GraphBuilder

VTK_FILE = ROOT / "tests" / "fixtures" / "smoke_test.vtk"


def main():
    print(f"\n{'='*50}")
    print(f"  VTK -> Graph Builder Smoke Test")
    print(f"{'='*50}")

    # ── Step 1: Load & validate mesh ──────────────────────
    print(f"\n[1] Loading: {VTK_FILE}")
    mesh = load_mesh(str(VTK_FILE))
    print(f"    OK Mesh loaded")
    print(f"      coordinates : {mesh.coordinates.shape}")
    print(f"      elements    : {len(mesh.elements)} block(s)")
    print(f"      element type: {mesh.elements[0].element_type!r}")

    # ── Step 2: Build graph ───────────────────────────────
    print(f"\n[2] Building graph...")
    builder = GraphBuilder()
    data = builder.build(mesh)
    print(f"    OK Graph built")

    # ── Step 3: Report shapes ─────────────────────────────
    print(f"\n[3] PyG Data object contents:")
    print(f"    data.x          : {tuple(data.x.shape)}  (node features)")
    print(f"    data.edge_index : {tuple(data.edge_index.shape)}  (edge connectivity)")
    print(f"    data.edge_attr  : {tuple(data.edge_attr.shape)}  (edge features)")
    print(f"    data.u          : {tuple(data.u.shape)}  (global features)")

    # ── Step 4: Verify multi-hot node flags ───────────────
    print(f"\n[4] Node type flags [is_interior, is_boundary, is_load]:")
    flags = data.x[:, 3:6].numpy()
    for i, row in enumerate(flags):
        tags = []
        if row[0]: tags.append("interior")
        if row[1]: tags.append("boundary")
        if row[2]: tags.append("load")
        print(f"    node {i}: {row.astype(int).tolist()}  -> {', '.join(tags) or 'none'}")

    print(f"\n{'='*50}")
    print(f"  All checks passed OK")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
