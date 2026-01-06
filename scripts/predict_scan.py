#!/usr/bin/env python3
"""
Run inference on a single scan ID using a trained model.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

# Add parent directory to path to allow imports from src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.full_model import KeypointDetector, ModelConfig
from src.utils.config import load_yaml_config

def build_model_from_cfg(cfg: Dict) -> KeypointDetector:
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

def load_model(checkpoint_path: str, cfg: Dict, device: torch.device) -> torch.nn.Module:
    """Load the trained model from checkpoint."""
    model = build_model_from_cfg(cfg).to(device)
    
    # Load checkpoint
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)
    
    model.eval()
    return model

def load_scan(scan_id: str, processed_dir: str) -> Dict[str, np.ndarray]:
    """Load processed scan data."""
    file_path = Path(processed_dir) / f"{scan_id}.npz"
    if not file_path.exists():
        raise FileNotFoundError(f"Processed scan file not found: {file_path}")
    
    data = np.load(file_path)
    return {k: data[k] for k in data.files}

def predict(model: torch.nn.Module, data: Dict[str, np.ndarray], device: torch.device) -> np.ndarray:
    """Run inference on a single sample."""
    # Prepare input tensors
    points = torch.from_numpy(data["points"]).unsqueeze(0).to(device)  # (1, N, 3)
    normals = torch.from_numpy(data["normals"]).unsqueeze(0).to(device) # (1, N, 3)
    knn_idx = None
    if "knn_idx" in data:
        knn_idx = torch.from_numpy(data["knn_idx"]).unsqueeze(0)
    
    # Run model
    with torch.no_grad():
        output = model(points, normals, knn_idx=knn_idx)
        keypoints_pred = output["keypoints_pred"] # (1, K, 3)
        
    return keypoints_pred.squeeze(0).cpu().numpy()

def main():
    parser = argparse.ArgumentParser(description="Run inference on a single scan")
    parser.add_argument("scan_id", type=str, help="ID of the scan to predict (e.g. 12345)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="configs/knee.yaml", help="Path to config file")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    cfg = load_yaml_config(args.config)
    device = torch.device(args.device)
    
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, cfg, device)
    
    print(f"Loading scan {args.scan_id}...")
    try:
        data = load_scan(args.scan_id, cfg["mesh_processing"]["processed_dir"])
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure the scan ID exists in the processed data directory.")
        return

    # Run inference
    print("Running inference...")
    pred_norm = predict(model, data, device)
    
    # Unnormalize (meters)
    scale = data["scale"]
    centroid = data["centroid"]
    pred_orig = pred_norm * scale + centroid
    
    # Get ground truth if available
    gt_norm = data.get("keypoints")
    if gt_norm is not None:
        # If model was trained on subset, we need to filter GT to match
        if "selected_keypoints" in cfg["network"]:
            indices = cfg["network"]["selected_keypoints"]
            gt_norm = gt_norm[indices]
        gt_orig = gt_norm * scale + centroid
    else:
        gt_orig = None

    # Convert to millimeters for reporting
    pred_disp = pred_orig * 1000.0
    gt_disp = gt_orig * 1000.0 if gt_orig is not None else None

    keypoint_names = ["Knee Center", "Inside/Medial", "Outside/Lateral", "Thigh Center", "Shin Center"]
    if "selected_keypoints" in cfg["network"]:
        indices = cfg["network"]["selected_keypoints"]
        keypoint_names = [keypoint_names[i] for i in indices]
    
    print("\nPrediction Results:")
    print("-" * 60)
    print(f"{'Keypoint':<20} | {'Predicted (x, y, z)':<35}")
    print("-" * 60)
    
    for i, name in enumerate(keypoint_names):
        pred_str = f"({pred_disp[i, 0]:.2f}, {pred_disp[i, 1]:.2f}, {pred_disp[i, 2]:.2f})"
        print(f"{name:<20} | {pred_str:<35}")
        
    if gt_disp is not None:
        print("\nComparison with Ground Truth:")
        print("-" * 90)
        print(f"{'Keypoint':<20} | {'Predicted (mm)':<35} | {'Ground Truth (mm)':<35} | {'Error (mm)':<10}")
        print("-" * 90)
        for i, name in enumerate(keypoint_names):
            pred_str = f"({pred_disp[i, 0]:.2f}, {pred_disp[i, 1]:.2f}, {pred_disp[i, 2]:.2f})"
            gt_str = f"({gt_disp[i, 0]:.2f}, {gt_disp[i, 1]:.2f}, {gt_disp[i, 2]:.2f})"
            dist = np.linalg.norm(pred_disp[i] - gt_disp[i])
            print(f"{name:<20} | {pred_str:<35} | {gt_str:<35} | {dist:<10.4f}")
            
    print("-" * 90)
    
    # Print raw coordinates (space-separated, one per line)
    print("\nRaw Coordinates (mm):")
    for i in range(len(keypoint_names)):
        print(f"{pred_disp[i, 0]:.2f} {pred_disp[i, 1]:.2f} {pred_disp[i, 2]:.2f}")

if __name__ == "__main__":
    main()
