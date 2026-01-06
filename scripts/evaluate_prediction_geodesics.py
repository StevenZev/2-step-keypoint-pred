#!/usr/bin/env python3
"""
Evaluate model predictions by computing geodesic distances between 
predicted keypoints and ground truth keypoints.
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from glob import glob
import yaml
from scipy.spatial.distance import cdist
import trimesh
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pl_model import LitModel
from data.st_data import KPS_Geodesic_Dataset, NAMES2ID


def naive_read_pcd(pcd_path):
    """Read point cloud from .pcd file."""
    lines = open(pcd_path, 'r').readlines()
    idx = -1
    for i, line in enumerate(lines):
        if line.startswith('DATA ascii'):
            idx = i + 1
            break
    lines = lines[idx:]
    lines = [line.rstrip().split(' ') for line in lines]
    data = np.asarray(lines, dtype=np.float32)
    pc = data[:, :3]
    return pc, data


def find_nearest_point_index(keypoint, point_cloud):
    """Find the index of the nearest point in the point cloud to the keypoint."""
    # Ensure point_cloud is (N, 3)
    if point_cloud.shape[0] == 3 and point_cloud.shape[1] > 3:
        point_cloud = point_cloud.T  # Transpose to (N, 3)
    
    distances = np.linalg.norm(point_cloud - keypoint, axis=1)
    return np.argmin(distances)


def project_to_surface(predicted_keypoints, mesh):
    """
    Project predicted keypoints onto the nearest points on the mesh surface.
    
    Args:
        predicted_keypoints: (K, 3) array of predicted keypoint coordinates
        mesh: trimesh object representing the bone surface
        
    Returns:
        projected_keypoints: (K, 3) array of surface-projected coordinates
    """
    projected = []
    for kp in predicted_keypoints:
        # Find closest point on mesh surface
        closest_point, distance, _ = mesh.nearest.on_surface([kp])
        projected.append(closest_point[0])
    return np.array(projected)


def compute_geodesic_distances_from_matrix(pred_keypoints, gt_keypoints, geodesic_matrix, point_cloud):
    """
    Compute geodesic distances between predicted and ground truth keypoints.
    
    Args:
        pred_keypoints: (K, 3) predicted keypoint coordinates
        gt_keypoints: (K, 3) ground truth keypoint coordinates
        geodesic_matrix: (K, N) precomputed geodesic distances from GT keypoints to all points
        point_cloud: (N, 3) point cloud coordinates
        
    Returns:
        geodesic_distances: (K,) geodesic distance for each keypoint pair
    """
    num_keypoints = len(pred_keypoints)
    geodesic_distances = []
    
    for k in range(num_keypoints):
        # Find nearest point in cloud to predicted keypoint
        pred_idx = find_nearest_point_index(pred_keypoints[k], point_cloud)
        
        # Get geodesic distance from GT keypoint k to the predicted point
        geo_dist = geodesic_matrix[k, pred_idx]
        geodesic_distances.append(geo_dist)
    
    return np.array(geodesic_distances)


def evaluate_model(checkpoint_path, config_path, split='test', num_samples=None, use_projection=False, stl_root='dataset/stl_files'):
    """
    Evaluate model on test set and compute geodesic distances.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to config file
        split: Dataset split ('test', 'val', or 'train')
        num_samples: Number of samples to evaluate (None = all)
        use_projection: Whether to project predictions onto mesh surface
        stl_root: Root directory for STL mesh files
        
    Returns:
        all_geodesic_distances: List of geodesic distances for all keypoints
        results: Dictionary with detailed results per sample
    """
    print(f"\nLoading model from: {checkpoint_path}")
    model = LitModel.load_from_checkpoint(checkpoint_path)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    
    args = model.hparams.args
    
    print(f"Loading {split} dataset...")
    split_file = f'{split}.txt'
    dataset = KPS_Geodesic_Dataset(args, split_file, train=False)
    
    if num_samples is not None and num_samples < len(dataset):
        print(f"Evaluating on {num_samples}/{len(dataset)} samples")
        eval_size = num_samples
    else:
        eval_size = len(dataset)
        print(f"Evaluating on all {eval_size} samples")
    
    if use_projection:
        print(f"Surface projection: ENABLED (projecting predictions onto mesh)")
    else:
        print(f"Surface projection: DISABLED")
    
    all_geodesic_distances = []
    all_euclidean_distances = []
    all_projection_distances = []  # Track how far we moved points
    results = []
    
    print("\nRunning inference...")
    for i in range(eval_size):
        # Dataset now returns 4 values: pc, heat, geodesic_matrix, mesh_name
        batch = dataset[i]
        if len(batch) == 4:
            pc, heat, geodesic_matrix, mesh_name = batch
        else:
            # Old format (3 values)
            pc, heat, mesh_name = batch
            # Load geodesic matrix separately
            pcd_root = args.pcd_root
            class_id = args.class_id if hasattr(args, 'class_id') else NAMES2ID[args.class_name]
            geodesic_file = os.path.join(pcd_root, class_id, mesh_name + '.txt')
            
            if not os.path.exists(geodesic_file):
                print(f"  Warning: Geodesic file not found for {mesh_name}, skipping")
                continue
            
            geodesic_matrix = np.loadtxt(geodesic_file, delimiter=',')  # (K, N)
        
        # Run inference
        pc_tensor = torch.tensor(pc, dtype=torch.float32).unsqueeze(0)
        heat_tensor = torch.tensor(heat, dtype=torch.float32).unsqueeze(0)
        
        if torch.cuda.is_available():
            pc_tensor = pc_tensor.cuda()
            heat_tensor = heat_tensor.cuda()
        
        with torch.no_grad():
            pred_kps, gt_kps = model.infer(pc_tensor, heat_tensor)
            pred_kps = pred_kps.cpu().numpy().squeeze()  # (K, 3)
            gt_kps = gt_kps.cpu().numpy().squeeze()      # (K, 3)
        
        # Handle case where shapes don't match (some keypoints not matched)
        if pred_kps.ndim == 1:
            pred_kps = pred_kps.reshape(1, -1)
        if gt_kps.ndim == 1:
            gt_kps = gt_kps.reshape(1, -1)
            
        if pred_kps.shape[0] != gt_kps.shape[0]:
            print(f"  Warning: Shape mismatch for {mesh_name} - pred: {pred_kps.shape}, gt: {gt_kps.shape}, skipping")
            continue
        
        # Apply surface projection if enabled
        pred_kps_original = pred_kps.copy()
        if use_projection:
            stl_path = os.path.join(stl_root, f"{mesh_name}.stl")
            if os.path.exists(stl_path):
                try:
                    mesh = trimesh.load(stl_path, force='mesh')
                    pred_kps = project_to_surface(pred_kps, mesh)
                    
                    # Track projection distance
                    proj_dists = np.linalg.norm(pred_kps - pred_kps_original, axis=1)
                    all_projection_distances.extend(proj_dists.tolist())
                except Exception as e:
                    print(f"  Warning: Could not project for {mesh_name}: {e}")
            else:
                print(f"  Warning: STL not found for {mesh_name}, skipping projection")
        
        # Compute geodesic distances
        geodesic_dists = compute_geodesic_distances_from_matrix(
            pred_kps, gt_kps, geodesic_matrix, pc
        )
        
        # Compute Euclidean distances for comparison
        euclidean_dists = np.linalg.norm(pred_kps - gt_kps, axis=1)
        
        all_geodesic_distances.extend(geodesic_dists.tolist())
        all_euclidean_distances.extend(euclidean_dists.tolist())
        
        # Store detailed results
        results.append({
            'mesh_name': mesh_name,
            'geodesic_distances': geodesic_dists.tolist(),
            'euclidean_distances': euclidean_dists.tolist(),
            'mean_geodesic': float(np.mean(geodesic_dists)),
            'mean_euclidean': float(np.mean(euclidean_dists)),
            'max_geodesic': float(np.max(geodesic_dists)),
            'max_euclidean': float(np.max(euclidean_dists))
        })
        
        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{eval_size} samples...")
    
    print(f"\nEvaluation complete: {len(results)} samples processed")
    
    if use_projection and all_projection_distances:
        print(f"Projection stats: moved points by {np.mean(all_projection_distances):.4f}mm on average (max: {np.max(all_projection_distances):.4f}mm)")
    
    return all_geodesic_distances, all_euclidean_distances, results


def plot_geodesic_histogram(geodesic_distances, euclidean_distances, threshold=0.015, output_path=None):
    """
    Plot histogram of geodesic distances with vertical line at threshold.
    
    Args:
        geodesic_distances: List of geodesic distances
        euclidean_distances: List of Euclidean distances
        threshold: Value to mark with vertical line (default: 0.015)
        output_path: Path to save plot (optional)
    """
    geodesic_distances = np.array(geodesic_distances)
    euclidean_distances = np.array(euclidean_distances)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Geodesic distances
    n1, bins1, patches1 = ax1.hist(geodesic_distances, bins=50, alpha=0.7, color='steelblue', 
                                     edgecolor='black', label='Geodesic Distances')
    
    ax1.axvline(threshold, color='red', linestyle='--', linewidth=2, 
                label=f'Threshold: {threshold:.3f}mm')
    
    # Calculate statistics for geodesic
    mean_geo = np.mean(geodesic_distances)
    median_geo = np.median(geodesic_distances)
    std_geo = np.std(geodesic_distances)
    percentile_95_geo = np.percentile(geodesic_distances, 95)
    below_threshold = np.sum(geodesic_distances <= threshold)
    percentage_below = (below_threshold / len(geodesic_distances)) * 100
    
    stats_text_geo = (
        f"Geodesic Distance Statistics:\n"
        f"  Mean: {mean_geo:.4f}mm\n"
        f"  Median: {median_geo:.4f}mm\n"
        f"  Std Dev: {std_geo:.4f}mm\n"
        f"  95th %ile: {percentile_95_geo:.4f}mm\n"
        f"  Below {threshold}mm: {below_threshold}/{len(geodesic_distances)} ({percentage_below:.1f}%)"
    )
    
    ax1.text(0.98, 0.97, stats_text_geo, transform=ax1.transAxes,
             fontsize=10, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax1.set_xlabel('Geodesic Distance (mm)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title(f'Predicted vs Ground Truth - Geodesic Distance Distribution (N={len(geodesic_distances)} keypoints)', 
                  fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Add timestamp to plot
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    ax1.text(0.02, 0.02, f'Generated: {timestamp}', transform=ax1.transAxes,
             fontsize=8, verticalalignment='bottom', horizontalalignment='left',
             alpha=0.7, style='italic')
    
    # Plot 2: Euclidean distances
    n2, bins2, patches2 = ax2.hist(euclidean_distances, bins=50, alpha=0.7, color='coral', 
                                     edgecolor='black', label='Euclidean Distances')
    
    ax2.axvline(threshold, color='red', linestyle='--', linewidth=2, 
                label=f'Threshold: {threshold:.3f}mm')
    
    # Calculate statistics for Euclidean
    mean_euc = np.mean(euclidean_distances)
    median_euc = np.median(euclidean_distances)
    std_euc = np.std(euclidean_distances)
    percentile_95_euc = np.percentile(euclidean_distances, 95)
    below_threshold_euc = np.sum(euclidean_distances <= threshold)
    percentage_below_euc = (below_threshold_euc / len(euclidean_distances)) * 100
    
    stats_text_euc = (
        f"Euclidean Distance Statistics:\n"
        f"  Mean: {mean_euc:.4f}mm\n"
        f"  Median: {median_euc:.4f}mm\n"
        f"  Std Dev: {std_euc:.4f}mm\n"
        f"  95th %ile: {percentile_95_euc:.4f}mm\n"
        f"  Below {threshold}mm: {below_threshold_euc}/{len(euclidean_distances)} ({percentage_below_euc:.1f}%)"
    )
    
    ax2.text(0.98, 0.97, stats_text_euc, transform=ax2.transAxes,
             fontsize=10, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax2.set_xlabel('Euclidean Distance (mm)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title(f'Predicted vs Ground Truth - Euclidean Distance Distribution (N={len(euclidean_distances)} keypoints)', 
                  fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # Add timestamp to plot
    ax2.text(0.02, 0.02, f'Generated: {timestamp}', transform=ax2.transAxes,
             fontsize=8, verticalalignment='bottom', horizontalalignment='left',
             alpha=0.7, style='italic')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {output_path}")
    
    plt.show()
    
    # Print detailed statistics
    print("\n" + "="*70)
    print("PREDICTION ERROR ANALYSIS")
    print("="*70)
    print(f"Total keypoints analyzed: {len(geodesic_distances)}")
    print(f"Total scans: {len(geodesic_distances)//5}")
    
    print(f"\nGeodesic Distance Statistics:")
    print(f"  Mean:       {mean_geo:.4f} mm")
    print(f"  Median:     {median_geo:.4f} mm")
    print(f"  Std Dev:    {std_geo:.4f} mm")
    print(f"  Min:        {np.min(geodesic_distances):.4f} mm")
    print(f"  Max:        {np.max(geodesic_distances):.4f} mm")
    print(f"  90th %ile:  {np.percentile(geodesic_distances, 90):.4f} mm")
    print(f"  95th %ile:  {percentile_95_geo:.4f} mm")
    print(f"  99th %ile:  {np.percentile(geodesic_distances, 99):.4f} mm")
    
    print(f"\nEuclidean Distance Statistics:")
    print(f"  Mean:       {mean_euc:.4f} mm")
    print(f"  Median:     {median_euc:.4f} mm")
    print(f"  Std Dev:    {std_euc:.4f} mm")
    print(f"  Min:        {np.min(euclidean_distances):.4f} mm")
    print(f"  Max:        {np.max(euclidean_distances):.4f} mm")
    print(f"  90th %ile:  {np.percentile(euclidean_distances, 90):.4f} mm")
    print(f"  95th %ile:  {percentile_95_euc:.4f} mm")
    print(f"  99th %ile:  {np.percentile(euclidean_distances, 99):.4f} mm")
    
    print(f"\nThreshold Analysis ({threshold:.3f}mm):")
    print(f"  Geodesic below threshold: {below_threshold}/{len(geodesic_distances)} ({percentage_below:.1f}%)")
    print(f"  Euclidean below threshold: {below_threshold_euc}/{len(euclidean_distances)} ({percentage_below_euc:.1f}%)")
    print("="*70 + "\n")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate model predictions with geodesic distances')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config/stl_knee_right.yaml',
                        help='Path to config file')
    parser.add_argument('--split', type=str, default='test',
                        help='Dataset split to evaluate (train/val/test)')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Number of samples to evaluate (default: all)')
    parser.add_argument('--threshold', type=float, default=0.015,
                        help='Threshold value to mark on plot (mm)')
    parser.add_argument('--output', type=str, default='testing/threshold_results/prediction_geodesic_distances.png',
                        help='Output path for plot')
    parser.add_argument('--save_results', type=str, default='testing/threshold_results/prediction_results.json',
                        help='Path to save detailed results JSON')
    parser.add_argument('--project_to_surface', action='store_true',
                        help='Project predictions onto mesh surface (post-processing)')
    parser.add_argument('--stl_root', type=str, default='dataset/stl_files',
                        help='Root directory for STL mesh files')
    
    args = parser.parse_args()
    
    print("="*70)
    print("PREDICTION GEODESIC DISTANCE EVALUATION")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Config: {args.config}")
    print(f"Split: {args.split}")
    print(f"Threshold: {args.threshold}mm")
    print(f"Surface Projection: {'ENABLED' if args.project_to_surface else 'DISABLED'}")
    print(f"Output: {args.output}")
    print("="*70)
    
    # Evaluate model
    geodesic_dists, euclidean_dists, results = evaluate_model(
        args.checkpoint, args.config, args.split, args.num_samples, 
        use_projection=args.project_to_surface, stl_root=args.stl_root
    )
    
    if len(geodesic_dists) == 0:
        print("Error: No distances collected!")
        return
    
    # Create output directory
    output_dir = os.path.dirname(args.output)
    os.makedirs(output_dir, exist_ok=True)
    
    # Add timestamp to output filename
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_name = os.path.splitext(args.output)[0]
    ext = os.path.splitext(args.output)[1]
    output_with_timestamp = f"{base_name}_{timestamp_str}{ext}"
    
    # Save detailed results
    if args.save_results:
        with open(args.save_results, 'w') as f:
            json.dump({
                'summary': {
                    'total_samples': len(results),
                    'total_keypoints': len(geodesic_dists),
                    'mean_geodesic': float(np.mean(geodesic_dists)),
                    'mean_euclidean': float(np.mean(euclidean_dists)),
                    'median_geodesic': float(np.median(geodesic_dists)),
                    'median_euclidean': float(np.median(euclidean_dists)),
                },
                'per_sample': results
            }, f, indent=2)
        print(f"Detailed results saved to: {args.save_results}")
    
    # Plot histogram
    plot_geodesic_histogram(geodesic_dists, euclidean_dists, 
                            threshold=args.threshold, output_path=output_with_timestamp)


if __name__ == '__main__':
    main()
