"""
Per-structure evaluation script for MeshGraphNet.

Groups test samples by shape_id (geometry), runs inference, and reports
per-structure metrics. This is the empirical test for whether the global
broadcast mechanism compensates for graph diameter > 15 hops (ADR-007
Challenge 6).

Reports per structure:
  - Number of samples (load variants)
  - Graph diameter (max shortest path)
  - Node/element counts
  - Per-field MAE and relative error (displacement, stress, von Mises)
  - Whether diameter > processor depth (flagged for analysis)

Usage:
    python tests/eval_per_structure.py --data-dir <path> --checkpoint <path>
    python tests/eval_per_structure.py --data-dir data/raw/Train/raw/train  # no checkpoint = random weights (shape test only)
"""

import sys
import os
import re
import argparse
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from mesh_loader.loader import load_mesh
from graph_builder import GraphBuilder
from models import MeshGraphNet, MeshGraphNetLoss


# =========================================================================
# Graph diameter computation (BFS-based)
# =========================================================================

def compute_graph_diameter(edge_index: np.ndarray, num_nodes: int) -> int:
    """
    Compute the graph diameter (longest shortest path) via BFS from
    every node. This is O(N * (N + E)) -- fine for meshes under ~2000 nodes.

    Parameters
    ----------
    edge_index : np.ndarray
        Shape (2, E) directed edge index.
    num_nodes : int
        Number of nodes in the graph.

    Returns
    -------
    int
        Graph diameter. Returns 0 for single-node graphs.
    """
    from collections import deque

    # Build adjacency list (undirected)
    adj = defaultdict(set)
    for i in range(edge_index.shape[1]):
        s, r = int(edge_index[0, i]), int(edge_index[1, i])
        adj[s].add(r)
        adj[r].add(s)

    max_dist = 0
    for start in range(num_nodes):
        visited = {start}
        queue = deque([(start, 0)])
        while queue:
            node, dist = queue.popleft()
            max_dist = max(max_dist, dist)
            for neighbor in adj[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, dist + 1))

    return max_dist


def extract_shape_id(filename: str) -> str:
    """Extract shape_id from filename like '00032_003_final_small_Load.h5'."""
    match = re.match(r"(\d+)_(\d+)_final_", filename)
    if match:
        return match.group(1)
    return filename  # fallback: use full filename


def extract_shape_and_loadcase(filename: str) -> tuple:
    """Extract (shape_id, load_case_id) from filename."""
    match = re.match(r"(\d+)_(\d+)_final_", filename)
    if match:
        return match.group(1), match.group(2)
    return filename, "unknown"


# =========================================================================
# Per-structure metrics
# =========================================================================

@torch.no_grad()
def evaluate_sample(model, data, targets):
    """Run inference on a single sample and compute per-field metrics."""
    out = model(data)
    metrics = {}

    # Displacement
    if "u" in targets:
        u_err = (out["u_pred"] - targets["u"]).abs()
        u_mag = targets["u"].abs().clamp(min=1e-10)
        metrics["u_mae"] = u_err.mean().item()
        metrics["u_rel"] = (u_err / u_mag).mean().item()

    # Stress
    if "sigma" in targets:
        s_err = (out["sigma_pred"] - targets["sigma"]).abs()
        s_mag = targets["sigma"].abs().clamp(min=1e-10)
        metrics["sigma_mae"] = s_err.mean().item()
        metrics["sigma_rel"] = (s_err / s_mag).mean().item()

    # Von Mises
    if "vm" in targets:
        vm_err = (out["vm"] - targets["vm"]).abs()
        vm_mag = targets["vm"].abs().clamp(min=1e-10)
        metrics["vm_mae"] = vm_err.mean().item()
        metrics["vm_rel"] = (vm_err / vm_mag).mean().item()

    return metrics


def aggregate_metrics(sample_metrics_list):
    """Average metrics across samples for a structure."""
    if not sample_metrics_list:
        return {}

    keys = sample_metrics_list[0].keys()
    agg = {}
    for k in keys:
        vals = [m[k] for m in sample_metrics_list if k in m]
        agg[k] = np.mean(vals) if vals else float("nan")
    return agg


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Per-structure MeshGraphNet evaluation")
    parser.add_argument("--data-dir", type=str,
                        default=r"data\raw\Train\raw\train",
                        help="Directory containing .h5 files")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (.pt). If None, uses random weights.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max total samples to process (for speed)")
    parser.add_argument("--max-structures", type=int, default=None,
                        help="Max unique structures to evaluate")
    parser.add_argument("--processor-depth", type=int, default=15,
                        help="GNN processor depth for diameter comparison")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Discover and group files by structure
    # ------------------------------------------------------------------
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = Path(__file__).resolve().parent.parent / data_dir

    h5_files = sorted(data_dir.glob("*.h5"))
    if not h5_files:
        print(f"ERROR: No .h5 files found in {data_dir}")
        sys.exit(1)

    # Group by shape_id
    structures = defaultdict(list)
    for f in h5_files:
        shape_id = extract_shape_id(f.name)
        structures[shape_id].append(f)

    # Limit structures if requested
    shape_ids = sorted(structures.keys())
    if args.max_structures:
        shape_ids = shape_ids[:args.max_structures]

    print(f"Found {len(h5_files)} samples across {len(structures)} structures")
    print(f"Evaluating {len(shape_ids)} structures")

    # ------------------------------------------------------------------
    # 2. Initialize model
    # ------------------------------------------------------------------
    model = MeshGraphNet(
        node_in_dim=8, edge_in_dim=4, global_in_dim=1,
        hidden_dim=128, num_processor_layers=args.processor_depth,
        stress_net_local_mp_layers=3,
        E=210.0e9, nu=0.3, yield_strength=420.0e6,
    )

    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint -- using random weights (testing pipeline only)")

    model.eval()
    builder = GraphBuilder(dtype="float32")

    # ------------------------------------------------------------------
    # 3. Evaluate each structure
    # ------------------------------------------------------------------
    results = []
    total_processed = 0

    for shape_id in shape_ids:
        files = structures[shape_id]
        structure_metrics = []
        structure_info = None

        for f in files:
            if args.max_samples and total_processed >= args.max_samples:
                break

            try:
                mesh = load_mesh(str(f), validate=True)
                data = builder.build(mesh)
            except Exception as e:
                print(f"  SKIP {f.name}: {e}")
                continue

            # Collect structure-level info from first sample
            if structure_info is None:
                edge_index_np = data.edge_index.numpy()
                num_nodes = data.x.shape[0]
                diameter = compute_graph_diameter(edge_index_np, num_nodes)
                structure_info = {
                    "shape_id": shape_id,
                    "num_nodes": num_nodes,
                    "num_elements": data.elem_conn.shape[0],
                    "num_edges": data.edge_index.shape[1],
                    "diameter": diameter,
                    "exceeds_depth": diameter > args.processor_depth,
                }

            # Build targets
            targets = {}
            if hasattr(data, "y_displacement"):
                targets["u"] = data.y_displacement
            if hasattr(data, "y_stress"):
                targets["sigma"] = data.y_stress
            if hasattr(data, "y_von_mises"):
                targets["vm"] = data.y_von_mises

            sample_metrics = evaluate_sample(model, data, targets)
            structure_metrics.append(sample_metrics)
            total_processed += 1

        if structure_info and structure_metrics:
            agg = aggregate_metrics(structure_metrics)
            results.append({**structure_info, "n_samples": len(structure_metrics), **agg})

    # ------------------------------------------------------------------
    # 4. Report
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("PER-STRUCTURE EVALUATION RESULTS")
    print("=" * 100)

    # Header
    header = (
        f"{'Shape':>6s} | {'Nodes':>5s} | {'Elems':>5s} | {'Diam':>4s} | "
        f"{'D>L?':>4s} | {'#Smp':>4s} | "
        f"{'u_MAE':>10s} | {'u_rel%':>7s} | "
        f"{'s_MAE':>10s} | {'s_rel%':>7s} | "
        f"{'vm_MAE':>10s} | {'vm_rel%':>7s}"
    )
    print(header)
    print("-" * len(header))

    # Sort by diameter (descending) to see the hardest cases first
    results.sort(key=lambda r: r["diameter"], reverse=True)

    for r in results:
        exceeds = "YES" if r["exceeds_depth"] else "no"
        u_mae = f"{r.get('u_mae', float('nan')):.2e}"
        u_rel = f"{r.get('u_rel', float('nan'))*100:.1f}"
        s_mae = f"{r.get('sigma_mae', float('nan')):.2e}"
        s_rel = f"{r.get('sigma_rel', float('nan'))*100:.1f}"
        vm_mae = f"{r.get('vm_mae', float('nan')):.2e}"
        vm_rel = f"{r.get('vm_rel', float('nan'))*100:.1f}"

        print(
            f"{r['shape_id']:>6s} | {r['num_nodes']:>5d} | {r['num_elements']:>5d} | "
            f"{r['diameter']:>4d} | {exceeds:>4s} | {r['n_samples']:>4d} | "
            f"{u_mae:>10s} | {u_rel:>6s}% | "
            f"{s_mae:>10s} | {s_rel:>6s}% | "
            f"{vm_mae:>10s} | {vm_rel:>6s}%"
        )

    # ------------------------------------------------------------------
    # 5. Summary statistics
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)

    diameters = [r["diameter"] for r in results]
    exceeding = [r for r in results if r["exceeds_depth"]]

    print(f"  Structures evaluated:    {len(results)}")
    print(f"  Total samples:           {total_processed}")
    print(f"  Diameter range:          {min(diameters)} - {max(diameters)}")
    print(f"  Diameter > {args.processor_depth} (depth):   {len(exceeding)} / {len(results)} structures")

    if exceeding:
        print(f"\n  --- Structures with diameter > {args.processor_depth} ---")
        for r in exceeding:
            print(f"    Shape {r['shape_id']}: diameter={r['diameter']}, "
                  f"nodes={r['num_nodes']}, vm_rel={r.get('vm_rel', float('nan'))*100:.1f}%")

    # Compare metrics: diameter <= depth vs diameter > depth
    within = [r for r in results if not r["exceeds_depth"]]
    if within and exceeding:
        def mean_metric(group, key):
            vals = [r[key] for r in group if key in r and not np.isnan(r[key])]
            return np.mean(vals) if vals else float("nan")

        print(f"\n  --- Diameter impact on accuracy ---")
        print(f"  {'Metric':<15s} | {'D <= {}'.format(args.processor_depth):>12s} | {'D > {}'.format(args.processor_depth):>12s} | {'Delta':>10s}")
        print(f"  {'-'*15} | {'-'*12} | {'-'*12} | {'-'*10}")

        for metric in ["u_rel", "sigma_rel", "vm_rel"]:
            m_within = mean_metric(within, metric)
            m_exceed = mean_metric(exceeding, metric)
            delta = m_exceed - m_within
            print(f"  {metric:<15s} | {m_within*100:>11.1f}% | {m_exceed*100:>11.1f}% | {delta*100:>+9.1f}%")

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
