#!/usr/bin/env python3
"""
Per-scan metric: does the predicted region contain the GT keypoint?

We treat "contain" as: there exists at least one predicted-region point whose geodesic
distance (on the saved kNN graph) to the GT keypoint is <= threshold (in meters).

This produces a hit-rate over a split and optionally lists missed scan IDs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.sparse import csr_matrix, csgraph

# Allow imports from project root
ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.knee_dataset import KneeDataset, KneeDatasetConfig, collate_fn  # noqa: E402
from src.models.full_model import KeypointDetector, ModelConfig  # noqa: E402
from src.utils.config import load_yaml_config  # noqa: E402


def build_model(cfg: Dict) -> KeypointDetector:
    num_keypoints = cfg["network"]["num_keypoints"]
    if "selected_keypoints" in cfg["network"]:
        num_keypoints = len(cfg["network"]["selected_keypoints"])
    model_cfg = ModelConfig(
        num_keypoints=num_keypoints,
        input_dim=cfg["network"]["prd"]["input_dim"],
        base_width=cfg["network"]["prd"].get("base_channels", 64),
        k_region=cfg["network"]["keypoint_head"]["k_region"],
        per_point_feature_dim=cfg["network"]["prd"].get("base_channels", 64) * 4,
        keypoint_hidden_dims=cfg["network"]["keypoint_head"]["hidden_dims"],
        loss_weights=cfg["loss_weights"],
        region_select=cfg["network"]["keypoint_head"].get("region_select", "topk"),
        region_seed_topk=cfg["network"]["keypoint_head"].get("region_seed_topk", 1),
    )
    return KeypointDetector(model_cfg)


def load_checkpoint(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> None:
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=False)


def build_graph(points_norm: np.ndarray, knn_idx: np.ndarray, scale: float) -> csr_matrix:
    n, g = knn_idx.shape
    rows = np.repeat(np.arange(n, dtype=np.int64), g)
    cols = knn_idx.reshape(-1).astype(np.int64)
    diffs = points_norm[rows] - points_norm[cols]
    weights = np.linalg.norm(diffs, axis=1).astype(np.float32) * float(scale)
    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    graph = graph.minimum(graph.T)
    return graph


def geodesic_distances_to_keypoint(
    points_norm: np.ndarray, knn_idx: np.ndarray, scale: float, gt_kp_norm: np.ndarray
) -> np.ndarray:
    graph = build_graph(points_norm, knn_idx, scale)
    anchor = int(np.argmin(np.linalg.norm(points_norm - gt_kp_norm[None, :], axis=1)))
    dists = csgraph.dijkstra(csgraph=graph, directed=False, indices=anchor)
    return dists.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate per-scan region hit-rate for GT keypoint coverage")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.05, help="Geodesic threshold in meters")
    parser.add_argument("--region-source", choices=["prd_argmax", "prd_prob", "fine"], default="fine")
    parser.add_argument("--prd-threshold", type=float, default=0.5, help="Used when region-source=prd_prob")
    parser.add_argument("--keypoint-index", type=int, default=0, help="Keypoint index within selected_keypoints")
    parser.add_argument("--output", type=str, default="outputs/region_hit_rate.json")
    parser.add_argument("--max-misses", type=int, default=50, help="Max missed scan IDs to store in JSON")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits_file = Path(cfg["mesh_processing"]["splits_dir"]) / "splits.json"
    ds_cfg = KneeDatasetConfig(
        processed_dir=cfg["mesh_processing"]["processed_dir"],
        split_file=str(splits_file),
        split_name=args.split,
        rotation_max_degrees=0.0,
        selected_indices=cfg["network"].get("selected_keypoints"),
    )
    dataset = KneeDataset(ds_cfg)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    model = build_model(cfg).to(device)
    load_checkpoint(model, Path(args.checkpoint), device)
    model.eval()

    n_total = 0
    n_hit = 0
    misses: List[str] = []
    min_dists: List[float] = []

    for batch in loader:
        scan_id = batch["ids"][0]
        xyz = batch["points"].to(device)
        normals = batch["normals"].to(device)
        knn = batch.get("knn_idx")
        if knn is None:
            raise ValueError(
                "knn_idx missing from dataset samples; required for geodesic hit-rate. "
                "Re-preprocess with save_knn_graph=true and use that processed_dir."
            )
        knn_np = knn[0].cpu().numpy()
        points_np = batch["points"][0].cpu().numpy()
        gt_kp = batch["keypoints"][0].cpu().numpy()[args.keypoint_index]  # (3,)
        scale = float(batch["scale"][0].cpu().numpy())

        with torch.no_grad():
            out = model(xyz, normals, knn_idx=knn.to(device))
        probs = out["probs"][0].detach().cpu().numpy()  # (N, K+1)

        if args.region_source == "fine":
            regions_idx = out.get("regions_idx")
            if regions_idx is None:
                raise ValueError(
                    "region-source=fine requires model to output regions_idx (use region_select=seed_knn)."
                )
            pred_idx = regions_idx[0, args.keypoint_index].detach().cpu().numpy().astype(np.int64)
            pred_mask = np.zeros(points_np.shape[0], dtype=bool)
            pred_mask[pred_idx] = True
        elif args.region_source == "prd_argmax":
            pred_mask = probs.argmax(axis=1) == (args.keypoint_index + 1)
        else:
            pred_mask = probs[:, args.keypoint_index + 1] >= float(args.prd_threshold)

        dists = geodesic_distances_to_keypoint(points_np, knn_np, scale, gt_kp)
        if pred_mask.any():
            min_dist = float(dists[pred_mask].min())
        else:
            min_dist = float("inf")
        min_dists.append(min_dist)

        hit = min_dist <= float(args.threshold)
        n_total += 1
        if hit:
            n_hit += 1
        elif len(misses) < args.max_misses:
            misses.append(scan_id)

    hit_rate = float(n_hit / n_total) if n_total else 0.0
    min_dists_arr = np.asarray(min_dists, dtype=np.float32)
    report = {
        "split": args.split,
        "threshold_m": float(args.threshold),
        "region_source": args.region_source,
        "prd_threshold": float(args.prd_threshold),
        "keypoint_index": int(args.keypoint_index),
        "counts": {"total": int(n_total), "hit": int(n_hit), "miss": int(n_total - n_hit)},
        "hit_rate": hit_rate,
        "min_geodesic_m": {
            "mean": float(np.mean(min_dists_arr[np.isfinite(min_dists_arr)])) if np.isfinite(min_dists_arr).any() else float("inf"),
            "median": float(np.median(min_dists_arr[np.isfinite(min_dists_arr)])) if np.isfinite(min_dists_arr).any() else float("inf"),
            "p90": float(np.quantile(min_dists_arr[np.isfinite(min_dists_arr)], 0.9)) if np.isfinite(min_dists_arr).any() else float("inf"),
        },
        "misses": misses,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved region hit-rate report to {out_path}")


if __name__ == "__main__":
    main()

