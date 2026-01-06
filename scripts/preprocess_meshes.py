#!/usr/bin/env python3
"""Preprocess raw knee STL meshes into point-cloud datasets."""

import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from src.utils.config import load_yaml_config
from src.utils.geometry import mirror_points, normalize_to_unit_sphere
from src.utils.logging_utils import setup_logging
from src.utils.sampling import build_region_labels, farthest_point_sampling, gpu_farthest_point_sampling
from scipy.spatial import cKDTree


def load_annotations(annotation_path: Path) -> Dict[str, Dict]:
    with annotation_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sample_point_cloud(mesh: trimesh.Trimesh, num_points: int) -> tuple[np.ndarray, np.ndarray]:
    points, face_indices = trimesh.sample.sample_surface_even(mesh, num_points)
    normals = mesh.face_normals[face_indices]
    return points.astype(np.float32), normals.astype(np.float32)


def process_mesh(
    mesh_path: Path,
    entry: Dict,
    cfg: Dict,
) -> Dict[str, np.ndarray]:
    mesh = trimesh.load_mesh(mesh_path, process=False)
    points, normals = sample_point_cloud(mesh, cfg["mesh_processing"]["sample_raw_points"])

    keypoints = np.asarray(entry["keypoints"], dtype=np.float32)

    if entry.get("class") == cfg["mesh_processing"].get("mirror_left_class"):
        # For left knees, swap keypoints 2 and 3 (indices 1 and 2) so that
        # keypoint ordering represents inside/outside consistently with right knees.
        if keypoints.shape[0] >= 3:
            keypoints[[1, 2]] = keypoints[[2, 1]]

        axis = cfg["mesh_processing"].get("mirror_axis", "x")
        points = mirror_points(points, axis)
        normals = mirror_points(normals, axis)
        keypoints = mirror_points(keypoints, axis)

    down_idx = gpu_farthest_point_sampling(
        points, cfg["mesh_processing"]["target_point_count"], device="cuda"
    )
    points = points[down_idx]
    normals = normals[down_idx]

    points_norm, scale, centroid = normalize_to_unit_sphere(points)
    normals = normals.astype(np.float32)
    keypoints_norm = (keypoints - centroid) / scale

    graph_k = int(cfg["mesh_processing"].get("region_graph_k", 20))
    knn_idx = None
    if cfg["mesh_processing"].get("save_knn_graph", False):
        tree = cKDTree(points_norm)
        _, neighbors = tree.query(points_norm, k=graph_k + 1)
        knn_idx = neighbors[:, 1:].astype(np.int64)  # drop self

    labels = build_region_labels(
        points_norm,
        keypoints_norm,
        k_region=cfg["network"]["keypoint_head"]["k_region"],
        metric=cfg["mesh_processing"].get("region_metric", "euclidean"),
        graph_k=graph_k,
    )

    sample = {
        "points": points_norm.astype(np.float32),
        "normals": normals.astype(np.float32),
        "labels": labels.astype(np.int64),
        "keypoints": keypoints_norm.astype(np.float32),
        "scale": np.asarray(scale, dtype=np.float32),
        "centroid": centroid.astype(np.float32),
    }
    if knn_idx is not None:
        sample["knn_idx"] = knn_idx
    return sample


def process_single(mesh_path_str: str, entry: Dict, worker_cfg: Dict) -> Tuple[str, bool, str]:
    mesh_path = Path(mesh_path_str)
    try:
        sample = process_mesh(mesh_path, entry, worker_cfg)
        sample_id = mesh_path.stem
        output_dir = Path(worker_cfg["mesh_processing"]["processed_dir"])
        payload = {
            "points": sample["points"],
            "normals": sample["normals"],
            "labels": sample["labels"],
            "keypoints": sample["keypoints"],
            "scale": sample["scale"],
            "centroid": sample["centroid"],
            "class_name": entry.get("class", "unknown"),
        }
        if "knn_idx" in sample:
            payload["knn_idx"] = sample["knn_idx"]
        np.savez_compressed(
            output_dir / f"{sample_id}.npz",
            **payload,
        )
        return sample_id, True, ""
    except Exception as exc:  # pylint: disable=broad-except
        return mesh_path.stem, False, str(exc)


def ensure_dirs(cfg: Dict) -> None:
    processed = Path(cfg["mesh_processing"]["processed_dir"])
    splits = Path(cfg["mesh_processing"]["splits_dir"])
    processed.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)


def build_splits(ids: List[str], cfg: Dict) -> Dict[str, List[str]]:
    train_ratio = cfg["mesh_processing"]["train_split"]
    val_ratio = cfg["mesh_processing"]["val_split"]
    test_ratio = cfg["mesh_processing"]["test_split"]
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")
    rng = np.random.default_rng(cfg["mesh_processing"]["splits_seed"])
    ids = np.array(ids)
    rng.shuffle(ids)
    n = len(ids)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return {
        "train": ids[:train_end].tolist(),
        "val": ids[train_end:val_end].tolist(),
        "test": ids[val_end:].tolist(),
    }


def save_splits(splits: Dict[str, List[str]], cfg: Dict) -> None:
    split_path = Path(cfg["mesh_processing"]["splits_dir"]) / "splits.json"
    with split_path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess knee STL dataset")
    parser.add_argument("--config", type=str, default="configs/knee.yaml")
    parser.add_argument("--annotations", type=str, default="dataset/annotations_flipped.json")
    parser.add_argument("--no-splits", action="store_true", help="Skip writing splits.json")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    ensure_dirs(cfg)

    log_dir = Path(cfg["experiment"]["output_dir"]) / "logs"
    logger = setup_logging(log_dir, "preprocess")
    logger.info("Starting preprocessing with config %s", args.config)

    annotations = load_annotations(Path(args.annotations))
    stl_dir = Path(cfg["mesh_processing"]["raw_mesh_dir"])
    output_dir = Path(cfg["mesh_processing"]["processed_dir"])

    logger.info("Loaded %d annotations", len(annotations))

    worker_cfg = {
        "mesh_processing": {
            "sample_raw_points": cfg["mesh_processing"]["sample_raw_points"],
            "target_point_count": cfg["mesh_processing"]["target_point_count"],
            "mirror_left_class": cfg["mesh_processing"].get("mirror_left_class"),
            "mirror_axis": cfg["mesh_processing"].get("mirror_axis", "x"),
            "processed_dir": cfg["mesh_processing"]["processed_dir"],
            "region_metric": cfg["mesh_processing"].get("region_metric", "euclidean"),
            "region_graph_k": cfg["mesh_processing"].get("region_graph_k", 20),
            "save_knn_graph": cfg["mesh_processing"].get("save_knn_graph", False),
        },
        "network": {
            "keypoint_head": {
                "k_region": cfg["network"]["keypoint_head"]["k_region"],
            }
        },
    }

    tasks: List[Tuple[str, Dict]] = []
    for mesh_name, entry in annotations.items():
        mesh_path = stl_dir / mesh_name
        if not mesh_path.exists():
            logger.warning("Missing mesh %s", mesh_path)
            continue
        tasks.append((str(mesh_path), entry))

    logger.info("Dispatching %d meshes", len(tasks))
    processed_ids: List[str] = []
    workers = cfg["mesh_processing"].get("preprocess_workers", 1)
    if workers > 1:
        logger.info("Using %d worker processes", workers)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
            future_map = {
                executor.submit(process_single, mesh_path, entry, worker_cfg): Path(mesh_path).name
                for mesh_path, entry in tasks
            }
            for future in as_completed(future_map):
                mesh_name = future_map[future]
                try:
                    sample_id, success, message = future.result()
                except Exception as exc:  # pylint: disable=broad-except
                    logger.error("Unhandled exception for %s: %s", mesh_name, exc)
                    continue
                if success:
                    processed_ids.append(sample_id)
                    logger.info("Finished %s", mesh_name)
                else:
                    logger.error("Failed %s: %s", mesh_name, message)
    else:
        for mesh_path, entry in tasks:
            sample_id, success, message = process_single(mesh_path, entry, worker_cfg)
            if success:
                processed_ids.append(sample_id)
                logger.info("Finished %s", Path(mesh_path).name)
            else:
                logger.error("Failed %s: %s", Path(mesh_path).name, message)

    splits = build_splits(processed_ids, cfg)
    if not args.no_splits:
        save_splits(splits, cfg)
    logger.info("Processed %d meshes", len(processed_ids))
    logger.info(
        "Split sizes - train: %d, val: %d, test: %d",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )


if __name__ == "__main__":
    main()
