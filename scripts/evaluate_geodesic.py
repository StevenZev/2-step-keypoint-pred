#!/usr/bin/env python3
"""Evaluate a trained keypoint detector and plot distance histograms."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from datetime import datetime
from torch.utils.data import DataLoader

# Ensure project root is on the Python path when the script is invoked directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.knee_dataset import KneeDataset, KneeDatasetConfig, collate_fn
from src.eval_keypoints import build_model as build_keypoint_model, compute_metrics
from src.utils.config import load_yaml_config


def _build_dataloader(cfg: Dict, split: str, batch_size: int, num_workers: int, pin_memory: bool) -> DataLoader:
    splits_file = Path(cfg["mesh_processing"]["splits_dir"]) / "splits.json"
    rotation = cfg["mesh_processing"].get("rotation_aug_degrees", 0.0) if split == "train" else 0.0
    
    selected_indices = cfg["network"].get("selected_keypoints")

    dataset_cfg = KneeDatasetConfig(
        processed_dir=cfg["mesh_processing"]["processed_dir"],
        split_file=str(splits_file),
        split_name=split,
        rotation_max_degrees=rotation,
        selected_indices=selected_indices,
    )
    dataset = KneeDataset(dataset_cfg)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )


def _run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, List[Dict[str, object]], np.ndarray]:
    model.eval()
    all_distances: List[np.ndarray] = []
    per_sample: List[Dict[str, object]] = []
    with torch.no_grad():
        for batch in loader:
            xyz = batch["points"].to(device)
            normals = batch["normals"].to(device)
            keypoints = batch["keypoints"].to(device)
            scales = batch["scale"].to(device)

            outputs = model(xyz, normals)
            pred = outputs["keypoints_pred"].cpu().numpy()
            gt = keypoints.cpu().numpy()
            # Distances in meters: denormalize by scale; centroid cancels for diff
            distances = np.linalg.norm(pred - gt, axis=-1) * scales.cpu().numpy().reshape(-1, 1)
            all_distances.append(distances)

            for idx, sample_id in enumerate(batch["ids"]):
                sample_dist = distances[idx]
                per_sample.append({
                    "id": sample_id,
                    "distances": sample_dist.tolist(),
                    "mean_distance": float(np.mean(sample_dist)),
                    "max_distance": float(np.max(sample_dist)),
                })

    if not all_distances:
        return np.array([]), per_sample, np.array([]).reshape(0, 5)
    
    # Stack all distances preserving keypoint dimension: (n_samples, n_keypoints)
    stacked = np.vstack(all_distances)
    flat = stacked.reshape(-1)
    return flat, per_sample, stacked


def _plot_histogram(distances: np.ndarray, thresholds: List[float], bins: int, output_path: Path) -> None:
    if distances.size == 0:
        print("No distances available to plot.")
        return

    # Distances are in meters; convert to mm for visualization
    distances_mm = distances * 1000.0
    thresholds_mm = [t * 1000.0 for t in thresholds]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(
        distances_mm,
        bins=bins,
        alpha=0.7,
        color="steelblue",
        edgecolor="black",
        label="Euclidean Distances",
    )

    for threshold in thresholds_mm:
        ax.axvline(
            threshold,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Threshold: {threshold:.1f}mm",
        )

    mean_val = float(np.mean(distances_mm))
    median_val = float(np.median(distances_mm))
    std_val = float(np.std(distances_mm))
    percentile_95 = float(np.percentile(distances_mm, 95))
    percentile_99 = float(np.percentile(distances_mm, 99))
    min_val = float(np.min(distances_mm))
    max_val = float(np.max(distances_mm))

    if thresholds:
        ref = thresholds_mm[0]
        below_ref = int((distances_mm <= ref).sum())
        pct_ref = below_ref / distances_mm.size * 100.0
        threshold_line = f"  Below {ref:.1f}mm: {below_ref}/{distances_mm.size} ({pct_ref:.1f}%)"
    else:
        threshold_line = ""

    stats_text = (
        "Euclidean Distance Statistics:\n"
        f"  Mean: {mean_val:.4f}mm\n"
        f"  Median: {median_val:.4f}mm\n"
        f"  Std Dev: {std_val:.4f}mm\n"
        f"  Min: {min_val:.4f}mm\n"
        f"  Max: {max_val:.4f}mm\n"
        f"  95th %ile: {percentile_95:.4f}mm\n"
        f"  99th %ile: {percentile_99:.4f}mm\n"
        f"{threshold_line}"
    ).rstrip()

    ax.text(
        0.98,
        0.97,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    ax.set_xlabel("Euclidean Distance (mm)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(
        f"Predicted vs Ground Truth - Euclidean Distance Distribution (N={distances.size} keypoints)",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.3)

    if thresholds:
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=11, loc="upper left")
    else:
        ax.legend(fontsize=11, loc="upper left")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ax.text(
        0.02,
        0.02,
        f"Generated: {timestamp}",
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        horizontalalignment="left",
        alpha=0.7,
        style="italic",
    )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_per_keypoint_histograms(
    stacked: np.ndarray, thresholds: List[float], bins: int, output_path: Path, keypoint_names: List[str]
) -> None:
    """Plot separate histograms (one per keypoint) in a single visualization."""
    if stacked.size == 0:
        print("No distances available to plot.")
        return

    num_keypoints = stacked.shape[1]
    cols = 3
    rows = (num_keypoints + cols - 1) // cols
    
    distances_mm = stacked * 1000.0

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten()

    for i in range(num_keypoints):
        ax = axes[i]
        distances = distances_mm[:, i]
        name = keypoint_names[i] if i < len(keypoint_names) else f"Keypoint {i}"

        ax.hist(
            distances,
            bins=bins,
            alpha=0.7,
            color="steelblue",
            edgecolor="black",
        )

        thresholds_mm = [t * 1000.0 for t in thresholds]
        for threshold in thresholds_mm:
            ax.axvline(
                threshold,
                color="red",
                linestyle="--",
                linewidth=1.5,
                alpha=0.7,
            )

        mean_val = float(np.mean(distances))
        median_val = float(np.median(distances))
        std_val = float(np.std(distances))
        min_val = float(np.min(distances))
        max_val = float(np.max(distances))

        if thresholds:
            ref = thresholds_mm[0]
            below_ref = int((distances <= ref).sum())
            pct_ref = below_ref / distances.size * 100.0
            threshold_line = f"Below {ref:.1f}mm: {pct_ref:.1f}%"
        else:
            threshold_line = ""

        stats_text = (
            f"Mean: {mean_val:.4f}mm\n"
            f"Median: {median_val:.4f}mm\n"
            f"Std: {std_val:.4f}mm\n"
            f"{threshold_line}"
        ).rstrip()

        ax.text(
            0.98,
            0.97,
            stats_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        ax.set_xlabel("Distance (mm)", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title(f"{name} (N={distances.size})", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(num_keypoints, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        "Per-Keypoint Distance Distribution - Predicted vs Ground Truth",
        fontsize=16,
        fontweight="bold",
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fig.text(
        0.02,
        0.02,
        f"Generated: {timestamp}",
        fontsize=8,
        verticalalignment="bottom",
        horizontalalignment="left",
        alpha=0.7,
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate keypoint detector distances and plot histogram")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a model checkpoint")
    parser.add_argument("--config", type=str, default="configs/knee.yaml", help="Path to YAML experiment config")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/knee_keypoint_baseline/distance_metrics.json",
        help="JSON path for metrics summary",
    )
    parser.add_argument(
        "--histogram",
        type=str,
        default="outputs/knee_keypoint_baseline/distance_hist.png",
        help="Output path for histogram image",
    )
    parser.add_argument(
        "--per-keypoint-histogram",
        type=str,
        default="outputs/knee_keypoint_baseline/distance_hist_per_keypoint.png",
        help="Output path for per-keypoint histogram image",
    )
    parser.add_argument("--thresholds", type=float, nargs="*", help="Optional override for SDR thresholds")
    parser.add_argument("--batch-size", type=int, default=None, help="Override evaluation batch size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override number of dataloader workers")
    parser.add_argument("--device", type=str, default=None, help="Device to run on (e.g. cuda, cpu)")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    device_str = args.device or (cfg["hardware"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    batch_size = args.batch_size or cfg["training"]["batch_size"]
    num_workers = args.num_workers if args.num_workers is not None else cfg["hardware"].get("num_workers", 0)
    pin_memory = cfg["hardware"].get("pin_memory", False)

    loader = _build_dataloader(cfg, args.split, batch_size, num_workers, pin_memory)
    print(f"Loaded {len(loader.dataset)} samples from {args.split} split")

    model = build_keypoint_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)

    distances, per_sample, stacked = _run_inference(model, loader, device)
    print(f"Collected distances for {distances.size} keypoints")

    thresholds = args.thresholds or cfg["eval"].get("sdr_thresholds", [])
    bins = cfg["eval"].get("histogram_bins", 40)
    metrics = compute_metrics(distances, thresholds) if distances.size else {}

    results = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "num_samples": len(loader.dataset),
        "num_keypoints": int(distances.size),
        "thresholds": thresholds,
        "metrics": metrics,
        "per_sample": per_sample,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved metrics to {output_path}")

    _plot_histogram(distances, thresholds, bins, Path(args.histogram))
    print(f"Histogram written to {args.histogram}")

    keypoint_names = ["Knee Center", "Inside/Medial", "Outside/Lateral", "Thigh Center", "Shin Center"]
    if "selected_keypoints" in cfg["network"]:
        indices = cfg["network"]["selected_keypoints"]
        keypoint_names = [keypoint_names[i] for i in indices]

    _plot_per_keypoint_histograms(stacked, thresholds, bins, Path(args.per_keypoint_histogram), keypoint_names)
    print(f"Per-keypoint histogram written to {args.per_keypoint_histogram}")

    if metrics:
        print("\nSummary metrics:")
        for key, val in metrics.items():
            print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
