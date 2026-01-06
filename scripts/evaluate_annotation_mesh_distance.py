#!/usr/bin/env python3
"""
Sanity check: distance from GT keypoints to mesh surface.

For each mesh, compute the distance (meters) from each annotated keypoint to the
closest point on the mesh surface. Report per-mesh mean/max distance and flag
outliers above a threshold (default: 5mm).

Tries trimesh closest-point queries; falls back to approximate KDTree over sampled
surface points if exact proximity fails.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Result:
    mesh_name: str
    ok: bool
    distances_m: List[float]
    mean_m: float
    max_m: float
    message: str = ""


def load_annotations(path: Path) -> Dict[str, Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def closest_point_distances_m(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """
    Return per-point distance to mesh surface in mesh units (assumed meters).
    """
    # Try trimesh's proximity (may require optional deps in some environments).
    try:
        prox = trimesh.proximity.ProximityQuery(mesh)
        _, dist, _ = prox.on_surface(points)
        return dist.astype(np.float32)
    except Exception:
        pass

    # Fallback: approximate by sampling surface points and using a KDTree.
    # This is sufficient for detecting gross annotation errors.
    sample_n = min(max(mesh.vertices.shape[0] * 5, 20000), 200000)
    surf_pts, _ = trimesh.sample.sample_surface_even(mesh, sample_n)
    tree = cKDTree(surf_pts)
    dists, _ = tree.query(points, k=1, workers=-1)
    return dists.astype(np.float32)


def process_one(mesh_dir: str, mesh_name: str, entry: Dict[str, Any]) -> Result:
    mesh_path = Path(mesh_dir) / mesh_name
    if not mesh_path.exists():
        return Result(mesh_name=mesh_name, ok=False, distances_m=[], mean_m=float("nan"), max_m=float("nan"), message="missing mesh")

    try:
        mesh = trimesh.load_mesh(mesh_path, process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.dump()))
        if not isinstance(mesh, trimesh.Trimesh):
            return Result(mesh_name=mesh_name, ok=False, distances_m=[], mean_m=float("nan"), max_m=float("nan"), message="unsupported mesh type")

        keypoints = np.asarray(entry["keypoints"], dtype=np.float32)
        if keypoints.ndim != 2 or keypoints.shape[1] != 3:
            return Result(mesh_name=mesh_name, ok=False, distances_m=[], mean_m=float("nan"), max_m=float("nan"), message="bad keypoints shape")

        dists = closest_point_distances_m(mesh, keypoints)
        mean_m = float(np.mean(dists))
        max_m = float(np.max(dists))
        return Result(mesh_name=mesh_name, ok=True, distances_m=dists.tolist(), mean_m=mean_m, max_m=max_m)
    except Exception as exc:
        return Result(mesh_name=mesh_name, ok=False, distances_m=[], mean_m=float("nan"), max_m=float("nan"), message=str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate distance from GT keypoints to mesh surface")
    parser.add_argument("--annotations", type=str, required=True)
    parser.add_argument("--mesh-dir", type=str, required=True)
    parser.add_argument("--threshold-mm", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-json", type=str, default="outputs/annotation_sanity/mesh_distances.json")
    parser.add_argument("--histogram", type=str, default="outputs/annotation_sanity/mesh_distance_hist.png")
    parser.add_argument("--top-n", type=int, default=25, help="Number of worst meshes to list")
    args = parser.parse_args()

    annotations = load_annotations(Path(args.annotations))
    mesh_dir = str(Path(args.mesh_dir))
    threshold_m = float(args.threshold_mm) / 1000.0

    results: List[Result] = []
    workers = max(int(args.workers), 1)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(process_one, mesh_dir, mesh_name, entry): mesh_name
                for mesh_name, entry in annotations.items()
            }
            for fut in as_completed(futs):
                results.append(fut.result())
    else:
        for mesh_name, entry in annotations.items():
            results.append(process_one(mesh_dir, mesh_name, entry))

    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]

    ok_sorted = sorted(ok, key=lambda r: r.mean_m, reverse=True)
    outliers_mean = [r for r in ok_sorted if r.mean_m > threshold_m]
    outliers_any = [r for r in ok_sorted if r.max_m > threshold_m]

    report = {
        "annotations": str(args.annotations),
        "mesh_dir": str(args.mesh_dir),
        "threshold_mm": float(args.threshold_mm),
        "counts": {"total": len(results), "ok": len(ok), "failed": len(failed)},
        "failed": [{"mesh": r.mesh_name, "message": r.message} for r in failed[: args.top_n]],
        "summary": {
            "mean_mm": {
                "avg": float(np.mean([r.mean_m for r in ok]) * 1000.0) if ok else float("nan"),
                "median": float(np.median([r.mean_m for r in ok]) * 1000.0) if ok else float("nan"),
                "p95": float(np.quantile([r.mean_m for r in ok], 0.95) * 1000.0) if ok else float("nan"),
            }
        },
        "outliers": {
            "by_mean": [
                {
                    "mesh": r.mesh_name,
                    "mean_mm": r.mean_m * 1000.0,
                    "max_mm": r.max_m * 1000.0,
                    "per_kp_mm": [d * 1000.0 for d in r.distances_m],
                }
                for r in outliers_mean[: args.top_n]
            ],
            "by_any": [
                {
                    "mesh": r.mesh_name,
                    "mean_mm": r.mean_m * 1000.0,
                    "max_mm": r.max_m * 1000.0,
                    "per_kp_mm": [d * 1000.0 for d in r.distances_m],
                }
                for r in outliers_any[: args.top_n]
            ],
        },
        "per_mesh": [
            {
                "mesh": r.mesh_name,
                "mean_mm": r.mean_m * 1000.0,
                "max_mm": r.max_m * 1000.0,
                "per_kp_mm": [d * 1000.0 for d in r.distances_m],
            }
            for r in ok
        ],
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Histogram (mean distance per mesh)
    import matplotlib.pyplot as plt  # local import

    means_mm = np.asarray([r.mean_m for r in ok], dtype=np.float32) * 1000.0
    plt.figure(figsize=(7, 4))
    plt.hist(means_mm, bins=50, color="steelblue", alpha=0.85)
    plt.axvline(float(args.threshold_mm), color="red", linestyle="--", linewidth=1, label=f"{args.threshold_mm:.1f} mm")
    plt.xlabel("Mean distance GT→mesh (mm)")
    plt.ylabel("Count (meshes)")
    plt.title("Annotation Sanity: Mean GT Keypoint Distance to Mesh")
    plt.legend(loc="upper right")
    out_hist = Path(args.histogram)
    out_hist.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_hist, bbox_inches="tight")
    plt.close()

    print(f"Wrote JSON: {out_json}")
    print(f"Wrote histogram: {out_hist}")
    print(f"Outliers by mean (> {args.threshold_mm:.1f}mm): {len(outliers_mean)}")
    print(f"Outliers by any  (> {args.threshold_mm:.1f}mm): {len(outliers_any)}")


if __name__ == "__main__":
    main()

