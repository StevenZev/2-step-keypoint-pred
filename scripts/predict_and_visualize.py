#!/usr/bin/env python3
"""Run inference on a single scan and visualize predicted regions + keypoints."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh
from collections import deque

# Allow imports from project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.full_model import KeypointDetector, ModelConfig  # noqa: E402
from src.utils.config import load_yaml_config  # noqa: E402


def build_model_from_cfg(cfg: Dict) -> KeypointDetector:
    num_keypoints = len(cfg["network"].get("selected_keypoints", [])) or cfg["network"]["num_keypoints"]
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


def load_model(checkpoint: Path, cfg: Dict, device: torch.device) -> KeypointDetector:
    model = build_model_from_cfg(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def load_sample(scan_id: str, processed_dir: Path) -> Dict[str, np.ndarray]:
    path = processed_dir / f"{scan_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Processed sample not found: {path}")
    data = np.load(path)
    return {k: data[k] for k in data.files}


def make_palette(k: int) -> np.ndarray:
    """Build a simple palette for background + K keypoints."""
    base = np.array(
        [
            [200, 200, 200],  # background
            [227, 26, 28],
            [51, 160, 44],
            [31, 120, 180],
            [255, 127, 0],
            [106, 61, 154],
            [177, 89, 40],
        ],
        dtype=np.uint8,
    )
    if k + 1 <= base.shape[0]:
        return base[: k + 1]
    extra = np.random.default_rng(0).integers(0, 255, size=(k + 1 - base.shape[0], 3), dtype=np.uint8)
    return np.vstack([base, extra])


def build_point_colors(probs: np.ndarray, mode: str, kp_idx: int) -> np.ndarray:
    """Create per-point colors from probs."""
    if mode == "labels":
        labels = probs.argmax(axis=1)
        palette = make_palette(probs.shape[1] - 1)
        colors = palette[np.clip(labels, 0, palette.shape[0] - 1)]
    elif mode == "prob":
        vals = probs[:, kp_idx + 1]  # skip background
        vals = (vals - vals.min()) / (np.ptp(vals) + 1e-8)
        cmap = plt.get_cmap("viridis")
        colors = (cmap(vals)[:, :3] * 255).astype(np.uint8)
    else:
        raise ValueError(f"Unknown color mode: {mode}")
    return colors


def make_keypoint_meshes(kps: np.ndarray, radius: float = 0.01) -> List[trimesh.Trimesh]:
    meshes = []
    for kp in kps:
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        sphere.apply_translation(kp)
        meshes.append(sphere)
    return meshes


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write an ASCII PLY with RGB colors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = points.shape[0]
    header = "\n".join(
        [
            "ply",
            "format ascii 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header",
        ]
    )
    with path.open("w", encoding="utf-8") as f:
        f.write(header + "\n")
        for p, c in zip(points, colors.astype(np.uint8)):
            f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")


def select_fine_region_indices(
    probs: np.ndarray,
    region_select: str,
    k_region: int,
    kp_idx: int,
    knn_idx: np.ndarray | None,
    seed_topk: int = 1,
) -> np.ndarray:
    """
    Reproduce the model's region selection for a single sample.

    - topk: pick top-k points by p(class).
    - seed_knn: seed at argmax p(class), then BFS expand over knn_idx until k points.
    """
    if probs.ndim != 2:
        raise ValueError(f"Expected probs shape (N,K+1), got {probs.shape}")
    n = probs.shape[0]
    if probs.shape[1] <= kp_idx + 1:
        raise ValueError(f"kp_idx={kp_idx} out of bounds for probs with {probs.shape[1] - 1} keypoints")

    region_select = (region_select or "topk").lower()
    scores = probs[:, kp_idx + 1]

    if region_select == "topk":
        k = min(int(k_region), n)
        if k <= 0:
            return np.zeros((0,), dtype=np.int64)
        idx = np.argpartition(scores, -k)[-k:]
        return idx.astype(np.int64)

    if region_select == "seed_knn":
        if knn_idx is None:
            raise ValueError("seed_knn requires knn_idx to be present in the processed npz")
        if knn_idx.shape[0] != n:
            raise ValueError(f"knn_idx N mismatch: probs N={n}, knn_idx N={knn_idx.shape[0]}")
        seed_topk = max(int(seed_topk), 1)
        seeds = np.argpartition(scores, -seed_topk)[-seed_topk:]
        seeds = seeds[np.argsort(scores[seeds])[::-1]].astype(int).tolist()
        # De-dup while preserving order (highest prob first)
        unique_seeds: list[int] = []
        seen: set[int] = set()
        for s in seeds:
            if s not in seen:
                seen.add(s)
                unique_seeds.append(int(s))

        selected_set: set[int] = set()
        selected: list[int] = []
        # Always include each seed first so one cluster can't starve others.
        for s in unique_seeds:
            if len(selected) >= k_region:
                break
            selected_set.add(s)
            selected.append(s)

        # Round-robin BFS expansion across seeds.
        visited_by_seed: list[set[int]] = [{s} for s in unique_seeds]
        queues: list[deque[int]] = [deque([s]) for s in unique_seeds]
        while len(selected) < k_region and any(q for q in queues):
            for si, q in enumerate(queues):
                if len(selected) >= k_region:
                    break
                if not q:
                    continue
                cur = int(q.popleft())
                for nb in knn_idx[cur].tolist():
                    nb = int(nb)
                    if nb in visited_by_seed[si]:
                        continue
                    visited_by_seed[si].add(nb)
                    q.append(nb)
                    if nb not in selected_set:
                        selected_set.add(nb)
                        selected.append(nb)
                        if len(selected) >= k_region:
                            break
        if not selected:
            selected = [int(unique_seeds[0])] if unique_seeds else [int(np.argmax(scores))]
        if len(selected) < k_region:
            selected.extend([selected[-1]] * (k_region - len(selected)))
        return np.asarray(selected[:k_region], dtype=np.int64)

    raise ValueError(f"Unsupported region_select: {region_select}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict and visualize regions/keypoints for a scan.")
    parser.add_argument("scan_id", type=str, help="Scan ID matching processed_npz (e.g., 12216)")
    parser.add_argument("--config", type=str, default="configs/knee_points_0_3_4.yaml", help="Config path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint (.pt or .ckpt)")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda or cpu)")
    parser.add_argument(
        "--color-mode",
        choices=["labels", "prob", "fine-region"],
        default="labels",
        help="Color by argmax labels, by a single keypoint probability, or by the exact fine-stage region points",
    )
    parser.add_argument("--keypoint-index", type=int, default=0, help="Keypoint index for prob coloring (0-based within selected_keypoints)")
    parser.add_argument("--denorm", action="store_true", help="Denormalize coords back to original space using centroid/scale")
    parser.add_argument("--kp-radius", type=float, default=0.01, help="Sphere radius for keypoint markers (in normalized units unless --denorm)")
    parser.add_argument("--export-ply-points", type=str, help="Optional path to save colored point cloud as PLY")
    parser.add_argument("--export-ply-fine-region", type=str, help="Optional path to save the fine-region points as a PLY (uses current region selection)")
    parser.add_argument("--export-ply-kp-pred", type=str, help="Optional path to save predicted keypoints as PLY")
    parser.add_argument("--export-ply-kp-gt", type=str, help="Optional path to save GT keypoints as PLY")
    parser.add_argument("--hide-kp-pred", action="store_true", help="Skip rendering predicted keypoints")
    parser.add_argument("--hide-kp-gt", action="store_true", help="Skip rendering GT keypoints")
    parser.add_argument("--no-show", action="store_true", help="Skip opening the interactive trimesh viewer")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    processed_dir = Path(cfg["mesh_processing"]["processed_dir"])
    data = load_sample(args.scan_id, processed_dir)

    model = load_model(Path(args.checkpoint), cfg, device)

    pts = torch.from_numpy(data["points"]).unsqueeze(0).to(device)
    nrm = torch.from_numpy(data["normals"]).unsqueeze(0).to(device)
    knn_idx = None
    if "knn_idx" in data:
        knn_idx = torch.from_numpy(data["knn_idx"]).unsqueeze(0)

    with torch.no_grad():
        out = model(pts, nrm, knn_idx=knn_idx)
    probs = out["probs"][0].cpu().numpy()  # (N, K+1)
    kp_pred = out["keypoints_pred"][0].cpu().numpy()  # (K, 3)
    regions_idx = out.get("regions_idx")
    if regions_idx is not None:
        regions_idx = regions_idx[0].cpu().numpy()  # (K, M)

    # Select GT keypoints matching subset, if present
    gt_kp = data.get("keypoints")
    if gt_kp is not None and "selected_keypoints" in cfg["network"]:
        idxs = cfg["network"]["selected_keypoints"]
        gt_kp = gt_kp[idxs]

    points = data["points"]
    keypoints = kp_pred
    if args.denorm:
        scale = data["scale"]
        centroid = data["centroid"]
        points = points * scale + centroid
        keypoints = keypoints * scale + centroid
        if gt_kp is not None:
            gt_kp = gt_kp * scale + centroid
        if regions_idx is not None:
            # regions_idx indexes the point cloud; keep indices, but we can compute region points in denorm space
            pass

    if args.color_mode in ("labels", "prob"):
        colors = build_point_colors(probs, args.color_mode, args.keypoint_index)
    else:
        region_select = cfg["network"]["keypoint_head"].get("region_select", "topk")
        k_region = int(cfg["network"]["keypoint_head"]["k_region"])
        seed_topk = cfg["network"]["keypoint_head"].get("region_seed_topk", 1)
        if regions_idx is not None:
            fine_idx = regions_idx[args.keypoint_index].astype(np.int64)
        else:
            fine_idx = select_fine_region_indices(
                probs=probs,
                region_select=region_select,
                k_region=k_region,
                kp_idx=args.keypoint_index,
                knn_idx=data.get("knn_idx"),
                seed_topk=seed_topk,
            )
        colors = np.tile(np.array([[200, 200, 200]], dtype=np.uint8), (points.shape[0], 1))
        colors[fine_idx] = np.array([255, 0, 0], dtype=np.uint8)
        seeds = [int(np.argmax(probs[:, args.keypoint_index + 1]))]
        if region_select == "seed_knn" and int(seed_topk) > 1:
            scores = probs[:, args.keypoint_index + 1]
            s = max(int(seed_topk), 1)
            seeds = np.argpartition(scores, -s)[-s:]
            seeds = seeds[np.argsort(scores[seeds])[::-1]].astype(int).tolist()
        if seeds:
            colors[seeds[0]] = np.array([0, 0, 0], dtype=np.uint8)  # top seed
            if len(seeds) > 1:
                colors[seeds[1:]] = np.array([0, 0, 255], dtype=np.uint8)  # other seeds
        print(
            f"Fine region selection: region_select={region_select}, k_region={k_region}, "
            f"selected={len(np.unique(fine_idx))}, seeds={seeds}"
        )
    # Debug info: label distribution
    labels = probs.argmax(axis=1)
    uniq, counts = np.unique(labels, return_counts=True)
    label_info = ", ".join(f"{u}:{c}" for u, c in zip(uniq, counts))
    print(f"Label distribution (argmax over probs): {label_info}")

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.points.PointCloud(points, colors=colors))

    # Numeric sanity: distance from predicted keypoint to selected region points and GT (if present)
    if args.color_mode == "fine-region":
        region_pts = points[fine_idx]
        pred_pt = keypoints[args.keypoint_index]
        d_pred = np.linalg.norm(region_pts - pred_pt[None, :], axis=1)
        print(f"Pred->region min/mean/max (same space as viz): {d_pred.min():.6f}/{d_pred.mean():.6f}/{d_pred.max():.6f}")
        if gt_kp is not None:
            gt_pt = gt_kp[args.keypoint_index]
            d_gt = np.linalg.norm(region_pts - gt_pt[None, :], axis=1)
            print(f"GT->region min/mean/max (same space as viz): {d_gt.min():.6f}/{d_gt.mean():.6f}/{d_gt.max():.6f}")

    # Predicted keypoints
    if not args.hide_kp_pred:
        for mesh in make_keypoint_meshes(keypoints, radius=args.kp_radius):
            mesh.visual.vertex_colors = [0, 0, 0, 255]
            scene.add_geometry(mesh)

    # Ground truth (optional) in green
    if gt_kp is not None and not args.hide_kp_gt:
        for mesh in make_keypoint_meshes(gt_kp, radius=args.kp_radius * 0.8):
            mesh.visual.vertex_colors = [0, 255, 0, 255]
            scene.add_geometry(mesh)

    # Optional exports
    if args.export_ply_points:
        write_ply(Path(args.export_ply_points), points, colors)
        print(f"Saved colored points to {args.export_ply_points}")
    if args.export_ply_fine_region:
        region_select = cfg["network"]["keypoint_head"].get("region_select", "topk")
        k_region = int(cfg["network"]["keypoint_head"]["k_region"])
        seed_topk = cfg["network"]["keypoint_head"].get("region_seed_topk", 1)
        if regions_idx is not None:
            fine_idx = regions_idx[args.keypoint_index].astype(np.int64)
        else:
            fine_idx = select_fine_region_indices(
                probs=probs,
                region_select=region_select,
                k_region=k_region,
                kp_idx=args.keypoint_index,
                knn_idx=data.get("knn_idx"),
                seed_topk=seed_topk,
            )
        region_points = points[fine_idx]
        region_colors = np.tile(np.array([[255, 0, 0]], dtype=np.uint8), (region_points.shape[0], 1))
        write_ply(Path(args.export_ply_fine_region), region_points, region_colors)
        print(f"Saved fine-region points to {args.export_ply_fine_region}")
    if args.export_ply_kp_pred:
        kp_colors = np.tile(np.array([[0, 0, 0]], dtype=np.uint8), (keypoints.shape[0], 1))
        write_ply(Path(args.export_ply_kp_pred), keypoints, kp_colors)
        print(f"Saved predicted keypoints to {args.export_ply_kp_pred}")
    if args.export_ply_kp_gt and gt_kp is not None:
        kp_colors = np.tile(np.array([[0, 255, 0]], dtype=np.uint8), (gt_kp.shape[0], 1))
        write_ply(Path(args.export_ply_kp_gt), gt_kp, kp_colors)
        print(f"Saved GT keypoints to {args.export_ply_kp_gt}")

    print(f"Loaded scan {args.scan_id} | points: {points.shape[0]} | device: {device}")
    print(f"Color mode: {args.color_mode} | keypoint_index (prob mode): {args.keypoint_index}")
    if not args.no_show:
        scene.show()


if __name__ == "__main__":
    main()
