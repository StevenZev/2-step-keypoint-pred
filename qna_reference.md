# Q&A Reference

## Implementation Clarifications

- **Question:** For FPS/ball query sampling, should we depend on existing operators like `pointnet2_ops` or implement them from scratch in PyTorch/NumPy?
  **Answer:** No constraints on dependencies; using CUDA-enabled ops is acceptable.

- **Question:** Do we already have skull/tibia meshes and annotations formatted as described, or should preprocessing handle unseen raw inputs?
  **Answer:** Dataset consists of raw knee STL scans only; annotations are supplied alongside in JSON.

- **Question:** During training, should PRD region construction use ground-truth labels (teacher forcing) or model predictions exclusively?
  **Answer:** Start with teacher-forced GT regions and ramp probabilistically toward model-predicted regions during training.

- **Question:** Is the warm-up phase (training PRD before full end-to-end optimization) mandatory, or can we attempt joint training from scratch?
  **Answer:** Yes, we will run a PRD-only warm-up (≈20–30 epochs) before full end-to-end training.

- **Question:** Should Double Softmax hyperparameters (`M`, `ε`) match the paper exactly or be exposed for tuning?
  **Answer:** Fix them to the paper’s values for baseline runs (no tuning by default).

## Dataset & Preprocessing

- **Question:** Do we need to standardize laterality by mirroring left knees into a common frame?
  **Answer:** Yes, mirroring left knees is acceptable to standardize laterality.

- **Question:** Approximately how many STL files are available, and how should we manage data splits?
  **Answer:** 933 STL files with consistent 70/15/15 train/val/test splits.

- **Question:** Can you share the JSON schema for the five keypoints so the dataset loader can parse it correctly?
  **Answer:** Schema is available in `dataset/annotations_flipped.json` and aligns with the raw STLs.

- **Question:** Do you prefer minimal augmentations (e.g., just rotations) or a broader set?
  **Answer:** Keep augmentations minimal; include rotations only.

- **Question:** Which PyTorch/CUDA stack should we target for the RTX 2080 Ti environment?
  **Answer:** CUDA 13.0 with driver 580.95.05 is currently installed (confirmed via `nvidia-smi`).

## Geometry & Metrics

- **Question:** Along which axis should we mirror left knees when standardizing laterality?
  **Answer:** Any axis choice is acceptable; raw scans lack a fixed coordinate frame.

- **Question:** Are keypoint coordinates in physical units or a normalized space?
  **Answer:** There is no real-world unit scale associated with the scans.

- **Question:** What point-count should we target after preprocessing downsampling?
  **Answer:** 60,000 points per scan is appropriate.

- **Question:** What rotation augmentation range should we apply given the lack of scale?
  **Answer:** Allow random rotations within ±15°.

- **Question:** Which SDR thresholds should we focus on for evaluation, and how should we visualize results?
  **Answer:** SDR is the primary metric; produce histograms of inferred point distances versus thresholds and include other useful visualizations as appropriate.
