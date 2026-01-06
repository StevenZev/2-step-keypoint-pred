# Actions Taken Summary

## Data & Preprocessing
- Removed old `data/` and rebuilt processed point clouds and splits from `dataset_processed`.
- Dropped scan `12183` from `data/splits/splits.json` and deleted `data/processed_pc/12183.npz` due to bad/mirrored GT.
- Dataloader now carries `scale`/`centroid` and supports `selected_keypoints`.

## Configurations Added/Updated
- `configs/knee_points_0_3_4.yaml`: initial subset (keypoints 0,3,4).
- `configs/knee_points_0_3_4_tuned.yaml`: larger capacity, higher k_region, adjusted losses.
- `configs/knee_regions_0_3_4_prd.yaml`: PRD-only runs with class weights, background down-weight, ignore background in Dice (multiple tweaks).
- `configs/knee_points_0_3_4_full.yaml`: full end-to-end with class-weighted PRD, AMP enabled.
- `configs/knee_points_0_3_4_full_finetune.yaml`: finetune from best full model with softer class weights.

## Code Fixes & Enhancements
- `src/eval_keypoints.py`: respects `selected_keypoints`, denormalizes distances (meters), correct unit labels.
- `scripts/evaluate_geodesic.py`: denormalizes distances, plots in mm, uses selected keypoints.
- `scripts/predict_scan.py`: reports predictions/errors in mm with correct labels.
- `scripts/predict_and_visualize.py`: hide keypoint markers flags, PLY export options, label distribution print.
- `src/losses/dice_penalty.py`: penalty ignores background; PRD loss supports class weights; Dice can ignore background.
- `src/train.py`: supports class weights, ignore-bg Dice, optional PRD/model checkpoint init, AMP training support.
- Added `scripts/run_hyper_sweep.sh` to generate softer hyperparameter variants, train, and evaluate sequentially.

## Training Runs (high level)
- PRD-only: initial collapse to background; later runs with aggressive class weights/ignore-bg Dice and smaller k_region yielded non-background argmax counts (thousands of points per keypoint on many scans).
- Full tuned (`knee_keypoint_0_3_4_tuned`): best val_loss ≈ 1.3707 (epoch ~471). Last eval (test) from last.ckpt: MRE ≈ 0.1429 m, SDR@0.10 ≈ 0.5154.
- Full AMP (`knee_keypoint_0_3_4_full`): best val_loss ≈ 2.6432 (epoch 41), later degraded.
- Finetune (`knee_keypoint_0_3_4_full_finetune`): best val_loss 2.0264 (epoch 14); test eval: MRE ≈ 0.1506 m, SDR@0.10 ≈ 0.4397.

## Notes on Regions
- Visualization showed earlier models collapsing to background; latest PRD-only run produced meaningful regions on many scans but still noisy on some. End-to-end models inherit PRD quality; class weighting and k_region tuning remain key levers.

## 2025-12-22 10:05 UTC
- Set up local `.venv` and installed `requirements.txt` so preprocessing can run without system packages.
- Added geodesic-based region labeling option (k-NN graph + Dijkstra) in preprocessing, configurable via `mesh_processing.region_metric`/`region_graph_k`.
- Created `configs/knee_right_geodesic_prd.yaml` for right-only subset, knee-center only, PRD-only tuning, and reduced target point count (30k) to speed geodesic labeling.
- Reprocessed `dataset_right_subset` (481 meshes) with geodesic regions → `data/processed_pc_right_geo` and splits at `data/splits_right_geo/splits.json` (train 336, val 72, test 73).
- Next: run PRD-only training with `PYTHONPATH=. .venv/bin/python src/train.py --config configs/knee_right_geodesic_prd.yaml` and evaluate region quality before enabling keypoint loss.

## 2025-12-22 10:25 UTC
- Ran PRD-only training on right-only geodesic regions (knee center only) with softB-like hyperparams using `configs/knee_right_geodesic_prd_softB.yaml`.
- Output: `outputs/knee_right_geodesic_prd_softB/best_model.pt` with best logged `val_loss=1.1665` (see `outputs/knee_right_geodesic_prd_softB/logs/train.log`).

## 2025-12-22 10:30 UTC
- Added full-model config for right-only geodesic dataset, knee-center-only, initializing PRD from the PRD-only run: `configs/knee_right_geodesic_full_softB.yaml`.
- Full-model run parameters: 100 epochs, PRD warmup 10 epochs, teacher forcing ramps from 1.0 down to 0.3 between epochs 10→70, AMP enabled, `k_region=60` to match preprocessing.

## 2025-12-22 12:10 UTC
- Full-model training completed: `outputs/knee_right_geodesic_full_softB/best_model.pt` with best logged `val_loss=1.4657` (see `outputs/knee_right_geodesic_full_softB/logs/train.log`).
- Test evaluation (knee center only): `outputs/knee_right_geodesic_full_softB/eval/test_metrics.json` → MRE 0.08997 m, SDR@0.02 0.0685, SDR@0.05 0.4658, SDR@0.10 0.7397.

## 2025-12-22 12:15 UTC
- Fixed `scripts/predict_and_visualize.py` for NumPy 2.x (`ndarray.ptp` removal) so `--color-mode prob` works again.

## 2025-12-22 12:25 UTC
- Added optional PRD spatial loss `prd_expected_distance_loss` (probability-weighted distance-to-GT keypoint) to reduce confidently wrong, overly broad regions; enabled via `loss_weights.prd_spatial`.
- Added fine-tune config `configs/knee_right_geodesic_full_softB_spatial.yaml` to continue from `outputs/knee_right_geodesic_full_softB/best_model.pt` with `prd_spatial: 0.2`.

## 2025-12-22 13:45 UTC
- Spatial-loss fine-tune completed: `outputs/knee_right_geodesic_full_softB_spatial/best_model.pt` with best logged `val_loss=1.4889` (see `outputs/knee_right_geodesic_full_softB_spatial/logs/train.log`).
- Test evaluation: `outputs/knee_right_geodesic_full_softB_spatial/eval/test_metrics.json` → MRE 0.09288 m, SDR@0.02 0.0822, SDR@0.05 0.4521, SDR@0.10 0.7260.

## 2025-12-22 14:00 UTC
- Implemented seed+neighborhood region selection (`region_select: seed_knn`) using a per-sample k-NN adjacency (`knn_idx`) saved during preprocessing; threads through dataset, training, eval, and visualization.
- Added preprocessing config `configs/knee_right_geodesic_preprocess_knn.yaml` to generate `data/processed_pc_right_geo_knn` without rewriting splits (use `scripts/preprocess_meshes.py --no-splits`).
- Added fine-tune config `configs/knee_right_geodesic_full_softB_seedknn.yaml` (starts from `outputs/knee_right_geodesic_full_softB_spatial/best_model.pt`) to try tighter regions via seeded neighborhood selection.

## 2025-12-22 20:00 UTC
- Seed+neighborhood run converged with best logged `val_loss=0.8152` at epoch 371 (see `outputs/knee_right_geodesic_full_softB_seedknn/logs/train.log`) and checkpoint `outputs/knee_right_geodesic_full_softB_seedknn/best_model.pt`.
- Test evaluation: `outputs/knee_right_geodesic_full_softB_seedknn/eval/test_metrics.json` → MRE 0.09949 m, SDR@0.02 0.1370, SDR@0.05 0.4247, SDR@0.10 0.6712.

## 2025-12-22 20:10 UTC
- Added `--color-mode fine-region` to `scripts/predict_and_visualize.py` to visualize the exact point subset passed into the keypoint head (`topk` or `seed_knn` depending on config). Also added `--export-ply-fine-region` for exporting only those points.

## 2025-12-22 20:20 UTC
- Increased seed+neighborhood fine-region size to reduce missed-GT cases: `configs/knee_right_geodesic_full_softB_seedknn.yaml` `k_region` 30 → 50.

## 2025-12-22 20:30 UTC
- Added multi-seed option for `seed_knn` via `network.keypoint_head.region_seed_topk` (default 1). Updated `configs/knee_right_geodesic_full_softB_seedknn.yaml` to use `region_seed_topk: 5` and enhanced fine-region visualization to show all seeds (top seed black point, other seeds blue points).

## 2025-12-22 20:40 UTC
- Fixed multi-seed `seed_knn` selection to always include all seeds first and expand round-robin, preventing a wrong high-confidence cluster from consuming the entire `k_region` budget before other seeds contribute.

## 2025-12-22 20:50 UTC
- Added fine-tune config `configs/knee_right_geodesic_full_softB_seedknn_ft.yaml` to continue from `outputs/knee_right_geodesic_full_softB_seedknn/best_model.pt` while training the keypoint head under multi-seed region selection (`region_seed_topk: 5`, `k_region: 100`).

## 2025-12-22 21:05 UTC
- Added `training.freeze_prd` support in `src/train.py` to freeze PRD weights and optimize only the keypoint head (optimizer now uses only `requires_grad` params).
- Added keypoint-head-only fine-tune config `configs/knee_right_keypoint_head_ft.yaml` (starts from `outputs/knee_right_geodesic_full_softB_seedknn_ft/best_model.pt`, multi-seed regions, PRD loss weights set to 0).

## 2025-12-22 21:15 UTC
- Added optional keypoint-head entropy regularizer (`loss_weights.keypoint_entropy`) to discourage averaging across multiple clusters in the fine region.
- Added fine-tune config `configs/knee_right_keypoint_head_ft_entropy.yaml` (PRD frozen, multi-seed region selection) to dial in fine-stage keypoint prediction with the entropy penalty.

## 2025-12-22 21:45 UTC
- Fixed `UnboundLocalError` in `src/models/full_model.py` when `teacher_labels` is used (initialize `regions_idx=None` before branching).

## 2025-12-22 22:05 UTC
- Keypoint-head entropy fine-tune converged with best `val_loss=0.2856` at epoch 249 (see `outputs/knee_right_keypoint_head_ft_entropy/logs/train.log`) and checkpoint `outputs/knee_right_keypoint_head_ft_entropy/best_model.pt`.
- Test evaluation: `outputs/knee_right_keypoint_head_ft_entropy/eval/test_metrics.json` → MRE 0.09051 m, SDR@0.02 0.1233, SDR@0.05 0.4795, SDR@0.10 0.6986.

## 2025-12-22 22:20 UTC
- Added `scripts/evaluate_prd_confusion.py` to compute a binary confusion matrix for PRD foreground prediction where GT positives are points within a geodesic threshold (meters, de-normalized) of the GT keypoint; outputs JSON with confusion matrix + precision/recall/F1/IoU.

## 2025-12-22 22:30 UTC
- Extended `scripts/evaluate_prd_confusion.py` with `--gt-mode labels` to compute the confusion matrix using saved per-point GT region labels (instead of geodesic threshold to GT keypoint).

## 2025-12-22 22:40 UTC
- Added `notebooks/prd_confusion_eval.ipynb` to set args, run `scripts/evaluate_prd_confusion.py`, and visualize the resulting confusion matrix + metrics.

## 2025-12-22 22:50 UTC
- Added `scripts/evaluate_region_hit_rate.py` and corresponding notebook section to compute per-scan hit-rate: whether predicted region points include a point within a geodesic threshold of the GT keypoint.

## 2025-12-22 23:00 UTC
- Added `scripts/evaluate_annotation_mesh_distance.py` to compute GT keypoint→mesh surface distances per mesh (right subset), generate a histogram, and list outliers above a threshold (default 5mm). Outputs: `outputs/annotation_sanity/right_subset_mesh_distance.json` and `outputs/annotation_sanity/right_subset_mesh_distance_hist.png`.
- Added notebook runner `notebooks/annotation_mesh_distance_sanity.ipynb`.

## 2025-12-28 20:15 UTC
- Removed 9 confirmed-bad scans from the right-subset dataset by quarantining STLs to `dataset_right_subset/stl_files_quarantined` and writing `dataset_right_subset/annotations_right_clean.json` (472 remaining).
- Reprocessed clean dataset with kNN graph saved: `data/processed_pc_right_clean_knn` and new splits `data/splits_right_clean/splits.json` (train 330, val 70, test 72).
- Added from-scratch training config using the current “best” setup (seeded multi-neighborhood regions + keypoint entropy): `configs/knee_right_clean_full_best.yaml`.

## 2025-12-28 20:45 UTC
- Trained clean from-scratch run `knee_right_clean_full_best` (see `outputs/knee_right_clean_full_best/logs/train.log`); best logged `val_loss=0.8694` at epoch 189 with checkpoint `outputs/knee_right_clean_full_best/best_model.pt`.
- Test evaluation: `outputs/knee_right_clean_full_best/eval/test_metrics.json` → MRE 0.09342 m, SDR@0.02 0.0694, SDR@0.05 0.3472, SDR@0.10 0.6389.

## 2025-12-30 00:10 UTC
- Added larger-capacity clean-dataset config for right-only knee-center training: `configs/knee_right_clean_full_best_large.yaml` (increased PRD base channels and keypoint head size; seed+knn multi-seed regions).
- Started training in background (nohup) and then early-stopped on request; see `outputs/knee_right_clean_full_best_large/nohup_train.log`.
- Resumed the same nohup training run; current PID stored at `outputs/knee_right_clean_full_best_large/nohup_pid.txt`.

## 2025-12-30 00:30 UTC
- Large-model clean run completed: `outputs/knee_right_clean_full_best_large/best_model.pt` with best logged `val_loss=0.8489` at epoch 258 (see `outputs/knee_right_clean_full_best_large/logs/train.log`).
- Test evaluation: `outputs/knee_right_clean_full_best_large/eval/test_metrics.json` → MRE 0.08728 m, SDR@0.02 0.1250, SDR@0.05 0.3333, SDR@0.10 0.6667.

## 2025-12-30 00:40 UTC
- Added hit-rate-focused large-model config `configs/knee_right_clean_full_best_large_hit.yaml` (region_seed_topk 10, k_region 200, longer/higher teacher forcing, higher `prd_spatial`) to prioritize fine-region GT coverage before further keypoint accuracy tuning.

## 2026-01-05 02:00 UTC
- Trained hit-rate-focused run `knee_right_clean_full_best_large_hit`; best logged `val_loss=0.7248` (epoch ~200s; see `outputs/knee_right_clean_full_best_large_hit/logs/train.log`) and checkpoint `outputs/knee_right_clean_full_best_large_hit/best_model.pt`.
- Keypoint test eval: `outputs/knee_right_clean_full_best_large_hit/eval/test_metrics.json` → MRE 0.07013 m, SDR@0.02 0.1111, SDR@0.05 0.5139, SDR@0.10 0.7778.
- Keypoint val eval: `outputs/knee_right_clean_full_best_large_hit/eval/val_metrics.json` → MRE 0.07091 m, SDR@0.02 0.0571, SDR@0.05 0.5286, SDR@0.10 0.7857.
- Fine-region hit-rate @5cm geodesic: val `outputs/knee_right_clean_full_best_large_hit/eval/region_hit_rate_val.json` → 0.8000, test `outputs/knee_right_clean_full_best_large_hit/eval/region_hit_rate_test.json` → 0.6944.
- PRD confusion (GT=labels, pred=argmax): `outputs/knee_right_clean_full_best_large_hit/eval/prd_confusion_labels_test.json` → precision 0.1366, recall 0.2324, F1 0.1721, IoU 0.0941.

## 2026-01-05 02:15 UTC
- Added keypoint-head-only fine-tune sweep configs (freeze PRD) to tune `keypoint_entropy` while keeping hit-rate-friendly region selection: `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_001.yaml`, `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002.yaml`, `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_005.yaml`.
- Added runner `scripts/run_kp_entropy_sweep.sh` to train and evaluate val/test for each config sequentially.

## 2026-01-05 03:00 UTC
- Completed keypoint-head-only entropy sweep (PRD frozen) starting from `outputs/knee_right_clean_full_best_large_hit/best_model.pt`.
- Entropy=0.01: val `outputs/knee_right_clean_large_hit_kpft_entropy_001/eval/val_metrics.json` MRE 0.06865 m, SDR@0.05 0.5000; test `outputs/knee_right_clean_large_hit_kpft_entropy_001/eval/test_metrics.json` MRE 0.07060 m, SDR@0.05 0.4861, SDR@0.10 0.7917.
- Entropy=0.02: val `outputs/knee_right_clean_large_hit_kpft_entropy_002/eval/val_metrics.json` MRE 0.06637 m, SDR@0.05 0.5429; test `outputs/knee_right_clean_large_hit_kpft_entropy_002/eval/test_metrics.json` MRE 0.06986 m, SDR@0.05 0.5139, SDR@0.10 0.7917.
- Entropy=0.05: val `outputs/knee_right_clean_large_hit_kpft_entropy_005/eval/val_metrics.json` MRE 0.06871 m, SDR@0.05 0.5143; test `outputs/knee_right_clean_large_hit_kpft_entropy_005/eval/test_metrics.json` MRE 0.07173 m, SDR@0.05 0.4861, SDR@0.10 0.7778.

## 2026-01-05 03:10 UTC
- Selected entropy=0.02 run as current best checkpoint for follow-up experiments: `outputs/knee_right_clean_large_hit_kpft_entropy_002/best_model.pt`.
- Inference+viz (example scan `13751`): `PYTHONPATH=. .venv/bin/python scripts/predict_and_visualize.py 13751 --config configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002.yaml --checkpoint outputs/knee_right_clean_large_hit_kpft_entropy_002/best_model.pt --denorm --color-mode fine-region`.

## 2026-01-05 03:20 UTC
- Fine-region hit-rate @5cm (geodesic threshold) for entropy=0.02 finetune: val 0.84, test 0.69 (see `outputs/region_hit_rate.json`).

## 2026-01-05 03:35 UTC
- Ran inference-time (no retraining) ablations to increase fine-region coverage by increasing `region_seed_topk` and `k_region` while keeping checkpoint fixed at `outputs/knee_right_clean_large_hit_kpft_entropy_002/best_model.pt`.
- Ablation A config `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k300.yaml`:
  - Fine-region hit-rate @5cm: val `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k300/eval/region_hit_rate_val.json` → 0.8429; test `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k300/eval/region_hit_rate_test.json` → 0.7361.
  - Keypoint metrics: val `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k300/eval/val_metrics.json` → MRE 0.07220 m, SDR@0.05 0.5000, SDR@0.10 0.7714; test `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k300/eval/test_metrics.json` → MRE 0.07086 m, SDR@0.05 0.5139, SDR@0.10 0.7639.
- Ablation B config `configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400.yaml`:
  - Fine-region hit-rate @5cm: val `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400/eval/region_hit_rate_val.json` → 0.9000; test `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400/eval/region_hit_rate_test.json` → 0.7778.
  - Keypoint metrics: val `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400/eval/val_metrics.json` → MRE 0.07286 m, SDR@0.05 0.5000, SDR@0.10 0.7571; test `outputs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400/eval/test_metrics.json` → MRE 0.07011 m, SDR@0.05 0.4722, SDR@0.10 0.7917.

## 2026-01-05 03:45 UTC
- Added eval runner to re-run region hit-rate + keypoint metrics sequentially across the baseline and ablation configs: `scripts/run_region_kp_eval_pair.sh`.

## 2026-01-05 04:05 UTC
- Added k400 keypoint-head finetune configs (PRD frozen) to try recovering SDR@0.05 while keeping higher coverage from `region_seed_topk=20` / `k_region=400`:
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_k400_entropy_003.yaml`
  - `configs/sweep_runs/knee_right_clean_large_hit_kpft_k400_entropy_005.yaml`
- Added sequential runner to train+eval both: `scripts/run_kp_entropy_sweep_k400.sh` (runs `src/train.py`, `scripts/evaluate_region_hit_rate.py`, and `src/eval_keypoints.py` for each config).

## 2026-01-05 04:25 UTC
- Completed k400 finetunes (PRD frozen, `region_seed_topk=20`, `k_region=400`), evaluating both region hit-rate @5cm and keypoint SDR:
  - Entropy=0.03: test `outputs/knee_right_clean_large_hit_kpft_k400_entropy_003/eval/test_metrics.json` → MRE 0.07311 m, SDR@0.05 0.5000, SDR@0.10 0.7917; hit-rate test `outputs/knee_right_clean_large_hit_kpft_k400_entropy_003/eval/region_hit_rate_test.json` → 0.7917.
  - Entropy=0.05: test `outputs/knee_right_clean_large_hit_kpft_k400_entropy_005/eval/test_metrics.json` → MRE 0.07037 m, SDR@0.05 0.5278, SDR@0.10 0.7778; hit-rate test `outputs/knee_right_clean_large_hit_kpft_k400_entropy_005/eval/region_hit_rate_test.json` → 0.7917.

## 2026-01-06 11:30 UTC
- Fixed resume logic in `src/train.py` so `best_val_loss` is persisted in `last.ckpt` and reloaded on resume; previously resuming would set the “best so far” baseline to the last epoch’s val loss, allowing a worse-than-historic “New best” to be reported/saved.
