#!/usr/bin/env python3
"""
Evaluate PRD region prediction via a binary confusion matrix.

Ground-truth positive points can be defined either:
1) by geodesic distance (on the saved kNN graph) to the GT keypoint being <= a threshold
   (in meters, de-normalized), or
2) by the saved per-point GT region labels (labels == 1 for single-keypoint runs).

Predicted positive points are defined from the model's PRD foreground probability
for the selected keypoint (default: argmax, or threshold on p_fg).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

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
    """
    Build a symmetric kNN graph with edge weights in meters.
    points_norm: (N,3) normalized points.
    knn_idx: (N,G) integer neighbor indices.
    """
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


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    tp = int(np.logical_and(y_true, y_pred).sum())
    tn = int(np.logical_and(~y_true, ~y_pred).sum())
    fp = int(np.logical_and(~y_true, y_pred).sum())
    fn = int(np.logical_and(y_true, ~y_pred).sum())
    return tp, fp, tn, fn


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PRD with a geodesic-threshold confusion matrix")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--gt-mode", choices=["geodesic", "labels"], default="geodesic")
    parser.add_argument("--threshold", type=float, default=0.05, help="Geodesic threshold in meters")
    parser.add_argument("--pred-mode", choices=["argmax", "prob"], default="argmax")
    parser.add_argument("--pred-threshold", type=float, default=0.5, help="Used when pred-mode=prob")
    parser.add_argument("--output", type=str, default="outputs/prd_confusion.json")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Require kNN graph for geodesic distances
    processed_dir = Path(cfg["mesh_processing"]["processed_dir"])
    splits_file = Path(cfg["mesh_processing"]["splits_dir"]) / "splits.json"
    ds_cfg = KneeDatasetConfig(
        processed_dir=str(processed_dir),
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

    total_tp = total_fp = total_tn = total_fn = 0
    for batch in loader:
        xyz = batch["points"].to(device)  # (1,N,3)
        normals = batch["normals"].to(device)
        knn = batch.get("knn_idx")
        points_np = batch["points"][0].cpu().numpy()

        with torch.no_grad():
            out = model(xyz, normals, knn_idx=knn.to(device))
        probs = out["probs"][0].detach().cpu().numpy()  # (N, 2) for 1 keypoint

        if args.gt_mode == "labels":
            labels = batch["labels"][0].cpu().numpy()
            # Single-keypoint runs: 1 is the keypoint region, 0 is background
            y_true = labels == 1
        else:
            if knn is None:
                raise ValueError(
                    "knn_idx missing from dataset samples; required for gt-mode=geodesic. "
                    "Re-preprocess with save_knn_graph=true and use that processed_dir."
                )
            knn_np = knn[0].cpu().numpy()
            gt_kp = batch["keypoints"][0].cpu().numpy()[0]  # selected keypoint 0 -> (3,)
            scale = float(batch["scale"][0].cpu().numpy())
            dists = geodesic_distances_to_keypoint(points_np, knn_np, scale, gt_kp)
            y_true = dists <= float(args.threshold)

        if args.pred_mode == "argmax":
            y_pred = probs.argmax(axis=1) == 1
        else:
            y_pred = probs[:, 1] >= float(args.pred_threshold)

        tp, fp, tn, fn = confusion_counts(y_true, y_pred)
        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

    precision = safe_div(total_tp, total_tp + total_fp)
    recall = safe_div(total_tp, total_tp + total_fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    iou = safe_div(total_tp, total_tp + total_fp + total_fn)

    report = {
        "split": args.split,
        "gt_mode": args.gt_mode,
        "threshold_m": float(args.threshold),
        "pred_mode": args.pred_mode,
        "pred_threshold": float(args.pred_threshold),
        "counts": {"tp": total_tp, "fp": total_fp, "tn": total_tn, "fn": total_fn},
        "confusion_matrix": [[total_tn, total_fp], [total_fn, total_tp]],
        "metrics": {"precision": precision, "recall": recall, "f1": f1, "iou": iou},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved PRD confusion report to {out_path}")


if __name__ == "__main__":
    main()
