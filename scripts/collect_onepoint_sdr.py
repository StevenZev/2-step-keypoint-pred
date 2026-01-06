#!/usr/bin/env python3
"""
Collect SDR@{5,10,25}mm for all 1-keypoint (knee center) configs that have checkpoints.

This evaluates checkpoints (no training) on val/test and prints a markdown table, and
writes a JSON summary for later reference.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

# Allow imports from project root
ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.knee_dataset import KneeDataset, KneeDatasetConfig, collate_fn  # noqa: E402
from src.models.full_model import KeypointDetector, ModelConfig  # noqa: E402
from src.utils.config import load_yaml_config  # noqa: E402


DEFAULT_THRESHOLDS_M = [0.005, 0.01, 0.025]


@dataclass(frozen=True)
class RunSpec:
    config_path: Path
    output_dir: Path
    checkpoint: Path
    name: str


def is_onepoint_knee_center(cfg: Dict[str, Any]) -> bool:
    net = cfg.get("network", {})
    if int(net.get("num_keypoints", 0)) != 1:
        return False
    selected = net.get("selected_keypoints", None)
    return selected == [0]


def discover_runs(config_roots: List[Path]) -> List[RunSpec]:
    runs: List[RunSpec] = []
    for root in config_roots:
        if not root.exists():
            continue
        for cfg_path in sorted(root.rglob("*.yaml")):
            try:
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(cfg, dict) or not is_onepoint_knee_center(cfg):
                continue
            exp = cfg.get("experiment", {})
            out_dir = exp.get("output_dir")
            name = exp.get("name", cfg_path.stem)
            if not out_dir:
                continue
            out_dir_path = (ROOT / out_dir).resolve() if not Path(out_dir).is_absolute() else Path(out_dir)
            ckpt = out_dir_path / "best_model.pt"
            if not ckpt.exists():
                continue
            runs.append(RunSpec(config_path=cfg_path, output_dir=out_dir_path, checkpoint=ckpt, name=str(name)))
    # Deduplicate by output_dir (prefer shorter path / deterministic order)
    seen = set()
    uniq: List[RunSpec] = []
    for r in runs:
        if r.output_dir in seen:
            continue
        seen.add(r.output_dir)
        uniq.append(r)
    return uniq


def build_model(cfg: Dict[str, Any]) -> KeypointDetector:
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


def eval_split(
    cfg: Dict[str, Any],
    checkpoint: Path,
    split: str,
    thresholds_m: List[float],
    device: torch.device,
    batch_size: int,
) -> Dict[str, Any]:
    model = build_model(cfg).to(device)
    load_checkpoint(model, checkpoint, device)
    model.eval()

    splits_file = Path(cfg["mesh_processing"]["splits_dir"]) / "splits.json"
    ds_cfg = KneeDatasetConfig(
        processed_dir=cfg["mesh_processing"]["processed_dir"],
        split_file=str(splits_file),
        split_name=split,
        rotation_max_degrees=0.0,
        selected_indices=cfg["network"].get("selected_keypoints"),
    )
    dataset = KneeDataset(ds_cfg)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    all_dists: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            xyz = batch["points"].to(device)
            normals = batch["normals"].to(device)
            gt = batch["keypoints"].to(device)  # (B, 1, 3)
            scales = batch["scale"].to(device)  # (B,)

            out = model(xyz, normals, knn_idx=batch.get("knn_idx"))
            if "keypoints_pred" not in out:
                out = model(xyz, normals, gt, knn_idx=batch.get("knn_idx"))
            pred = out["keypoints_pred"]  # (B, 1, 3)

            # Convert normalized distances to meters; centroid cancels for distances
            dists = torch.linalg.norm(pred - gt, dim=-1) * scales.view(-1, 1)  # (B, 1)
            all_dists.append(dists.detach().cpu().numpy().reshape(-1))

    dist_arr = np.concatenate(all_dists, axis=0) if all_dists else np.zeros((0,), dtype=np.float32)
    metrics: Dict[str, Any] = {"n": int(dist_arr.size), "mre_m": float(dist_arr.mean()) if dist_arr.size else float("nan")}
    for t in thresholds_m:
        metrics[f"sdr@{t:.3f}m"] = float((dist_arr <= t).mean()) if dist_arr.size else float("nan")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds-mm", type=float, nargs="+", default=[5.0, 10.0, 25.0])
    parser.add_argument("--split", choices=["val", "test", "both"], default="both")
    parser.add_argument("--output", type=str, default="outputs/onepoint_sdr_summary.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--config-roots",
        nargs="+",
        default=["configs", "configs/sweep_runs"],
        help="Roots to search for YAML configs.",
    )
    args = parser.parse_args()

    thresholds_m = [float(x) / 1000.0 for x in args.thresholds_mm]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    runs = discover_runs([ROOT / p for p in args.config_roots])
    runs.sort(key=lambda r: (r.output_dir.as_posix(), r.config_path.as_posix()))

    results: Dict[str, Any] = {
        "thresholds_mm": args.thresholds_mm,
        "thresholds_m": thresholds_m,
        "device": str(device),
        "runs": [],
    }

    splits: List[str]
    if args.split == "both":
        splits = ["val", "test"]
    else:
        splits = [args.split]

    for run in runs:
        cfg = load_yaml_config(str(run.config_path))
        entry: Dict[str, Any] = {
            "name": run.name,
            "config": str(run.config_path.relative_to(ROOT)),
            "output_dir": str(run.output_dir.relative_to(ROOT)) if str(run.output_dir).startswith(str(ROOT)) else str(run.output_dir),
            "checkpoint": str(run.checkpoint.relative_to(ROOT)) if str(run.checkpoint).startswith(str(ROOT)) else str(run.checkpoint),
        }
        for split in splits:
            entry[split] = eval_split(cfg, run.checkpoint, split, thresholds_m, device, batch_size=args.batch_size)
        results["runs"].append(entry)

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Print markdown table for quick copy/paste
    cols = ["Run", "Split", "N", "SDR@5mm", "SDR@10mm", "SDR@25mm"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for entry in results["runs"]:
        for split in splits:
            m = entry[split]
            row = [
                entry["name"],
                split,
                str(m["n"]),
                f'{m.get("sdr@0.005m", float("nan")):.4f}',
                f'{m.get("sdr@0.010m", float("nan")):.4f}',
                f'{m.get("sdr@0.025m", float("nan")):.4f}',
            ]
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()

