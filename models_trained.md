# Models Trained (Chronological)

This is a compact “run log” for model checkpoints trained in this repo, focusing on what changed vs the previous iteration. For full detail (commands, misc code changes, etc.) see `actions_taken.md`.

## 2025-12-22 — Right-only subset (geodesic regions), keypoint 0

### 1) PRD-only baseline (softB)
- **Config**: `configs/knee_right_geodesic_prd_softB.yaml`
- **Output**: `outputs/knee_right_geodesic_prd_softB/best_model.pt`
- **What changed vs prior**: first PRD-only model on `dataset_right_subset` using geodesic region labels (kNN graph + Dijkstra) and 30k point clouds to speed labeling.

### 2) Full model (init from PRD-only)
- **Config**: `configs/knee_right_geodesic_full_softB.yaml`
- **Output**: `outputs/knee_right_geodesic_full_softB/best_model.pt`
- **What changed**: enabled fine keypoint prediction stage; initialized PRD from the PRD-only checkpoint; teacher forcing schedule; `k_region` aligned with preprocessing.

### 3) Full model + PRD spatial loss finetune
- **Config**: `configs/knee_right_geodesic_full_softB_spatial.yaml`
- **Output**: `outputs/knee_right_geodesic_full_softB_spatial/best_model.pt`
- **What changed**: added `loss_weights.prd_spatial` (expected distance-to-GT penalty) to reduce confidently wrong / overly broad PRD regions.

### 4) Full model + seeded neighborhood region selection (“seed_knn”)
- **Config**: `configs/knee_right_geodesic_full_softB_seedknn.yaml`
- **Output**: `outputs/knee_right_geodesic_full_softB_seedknn/best_model.pt`
- **What changed**: fine-stage region selection switched from “top-k by PRD prob” to **seed + kNN-neighborhood expansion**; later iterations added **multi-seed** (`region_seed_topk`) and round-robin expansion to avoid one wrong cluster consuming the entire region.

### 5) Full model finetune with larger regions
- **Config**: `configs/knee_right_geodesic_full_softB_seedknn_ft.yaml`
- **Output**: `outputs/knee_right_geodesic_full_softB_seedknn_ft/best_model.pt`
- **What changed**: increased `k_region` and trained longer to reduce cases where the fine-region missed the GT keypoint.

### 6) Keypoint-head-only entropy finetune (PRD frozen)
- **Config**: `configs/knee_right_keypoint_head_ft_entropy.yaml`
- **Output**: `outputs/knee_right_keypoint_head_ft_entropy/best_model.pt`
- **What changed**: froze PRD and tuned only the keypoint head with `loss_weights.keypoint_entropy` to discourage averaging across multiple clusters inside the fine-region.

## 2025-12-28 → 2026-01-05 — Cleaned right-only dataset, keypoint 0

### 7) Clean dataset from-scratch baseline (“best so far” at the time)
- **Config**: `configs/knee_right_clean_full_best.yaml`
- **Output**: `outputs/knee_right_clean_full_best/best_model.pt`
- **What changed**: removed confirmed-bad annotation scans from the right-only dataset and reprocessed (`data/processed_pc_right_clean_knn`, `data/splits_right_clean`); trained from scratch with the current best region-selection + entropy setup.

### 8) Larger-capacity clean baseline
- **Config**: `configs/knee_right_clean_full_best_large.yaml`
- **Output**: `outputs/knee_right_clean_full_best_large/best_model.pt`
- **What changed**: increased PRD base width and keypoint head capacity to improve accuracy on the cleaned dataset.

### 9) Large model, hit-rate focused (coverage-first)
- **Config**: `configs/knee_right_clean_full_best_large_hit.yaml`
- **Output**: `outputs/knee_right_clean_full_best_large_hit/best_model.pt`
- **What changed**: tuned toward **fine-region GT coverage** (higher `region_seed_topk`, larger `k_region`, longer/higher teacher forcing, higher `prd_spatial`).
- **Primary result**: materially improved fine-region hit-rate @5cm vs the large baseline.

### 10) Keypoint-head-only entropy sweep (PRD frozen, keep hit-friendly regions)
- **Configs**:
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_001.yaml`
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002.yaml`
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_005.yaml`
- **Outputs**:
  - `outputs/knee_right_clean_large_hit_kpft_entropy_001/best_model.pt`
  - `outputs/knee_right_clean_large_hit_kpft_entropy_002/best_model.pt`
  - `outputs/knee_right_clean_large_hit_kpft_entropy_005/best_model.pt`
- **What changed**: kept PRD fixed and searched `loss_weights.keypoint_entropy` to improve fine-stage selection inside the predicted region.
- **Winner (from this sweep)**: `entropy=0.02` (`outputs/knee_right_clean_large_hit_kpft_entropy_002/best_model.pt`).

### 11) Inference-only region-size ablations (no training)
- **Configs**:
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k300.yaml`
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400.yaml`
- **What changed**: at inference/eval time only, increased `region_seed_topk` and `k_region` to raise “GT-in-region” hit-rate; observed the expected trade-off (coverage ↑, SDR@0.05 can ↓).

### 12) k400 finetunes to recover SDR@0.05 while keeping coverage
- **Configs**:
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_k400_entropy_003.yaml`
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_k400_entropy_005.yaml`
- **Outputs**:
  - `outputs/knee_right_clean_large_hit_kpft_k400_entropy_003/best_model.pt`
  - `outputs/knee_right_clean_large_hit_kpft_k400_entropy_005/best_model.pt`
- **What changed**: **fine-tuned** keypoint head (PRD frozen) using the larger region settings (`region_seed_topk=20`, `k_region=400`) and adjusted entropy to regain 5cm accuracy without losing hit-rate.
- **Best balanced checkpoint (so far)**: `outputs/knee_right_clean_large_hit_kpft_k400_entropy_005/best_model.pt`.

