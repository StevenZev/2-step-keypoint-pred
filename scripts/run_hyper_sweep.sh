#!/usr/bin/env bash
# Run a small sweep of full models with softer hyperparameters, sequentially.
# Each variant copies the base config, applies tweaks, trains, then evaluates.

set -euo pipefail

BASE_CFG="configs/knee_points_0_3_4_full.yaml"
SWEEP_DIR="configs/sweep_runs"
mkdir -p "$SWEEP_DIR"

python - <<'PY'
import copy, os, pathlib, yaml

base_path = pathlib.Path("configs/knee_points_0_3_4_full.yaml")
base = yaml.safe_load(base_path.read_text())

variants = [
    {
        "name": "full_softA",
        "changes": {
            "experiment.name": "knee_keypoint_0_3_4_full_softA",
            "experiment.output_dir": "outputs/knee_keypoint_0_3_4_full_softA",
            "training.num_epochs": 120,
            "training.prd_warmup_epochs": 10,
            "training.optimizer.lr": 0.0005,
            "training.label_ramp.min_teacher_prob": 0.2,
            "loss_weights.prd_class_weights": [0.05, 1.5, 1.5, 1.5],
            "loss_weights.prd_ce": 1.5,
            "network.keypoint_head.k_region": 50,
            "init.model_checkpoint": "outputs/knee_keypoint_0_3_4_full_finetune/best_model.pt",
        },
    },
    {
        "name": "full_softB",
        "changes": {
            "experiment.name": "knee_keypoint_0_3_4_full_softB",
            "experiment.output_dir": "outputs/knee_keypoint_0_3_4_full_softB",
            "training.num_epochs": 120,
            "training.prd_warmup_epochs": 10,
            "training.optimizer.lr": 0.0006,
            "training.label_ramp.min_teacher_prob": 0.2,
            "loss_weights.prd_class_weights": [0.02, 1.6, 1.6, 1.6],
            "loss_weights.prd_ce": 1.3,
            "network.keypoint_head.k_region": 60,
            "init.model_checkpoint": "outputs/knee_keypoint_0_3_4_full_finetune/best_model.pt",
        },
    },
    {
        "name": "full_softC",
        "changes": {
            "experiment.name": "knee_keypoint_0_3_4_full_softC",
            "experiment.output_dir": "outputs/knee_keypoint_0_3_4_full_softC",
            "training.num_epochs": 100,
            "training.prd_warmup_epochs": 8,
            "training.optimizer.lr": 0.0005,
            "training.label_ramp.min_teacher_prob": 0.3,
            "loss_weights.prd_class_weights": [0.05, 1.4, 1.4, 1.4],
            "loss_weights.prd_ce": 1.2,
            "network.keypoint_head.k_region": 55,
            "init.model_checkpoint": "outputs/knee_keypoint_0_3_4_full_finetune/best_model.pt",
        },
    },
    {
        "name": "full_softD",
        "changes": {
            "experiment.name": "knee_keypoint_0_3_4_full_softD",
            "experiment.output_dir": "outputs/knee_keypoint_0_3_4_full_softD",
            "training.num_epochs": 100,
            "training.prd_warmup_epochs": 8,
            "training.optimizer.lr": 0.0004,
            "training.label_ramp.min_teacher_prob": 0.3,
            "loss_weights.prd_class_weights": [0.03, 1.5, 1.5, 1.5],
            "loss_weights.prd_ce": 1.4,
            "network.keypoint_head.k_region": 60,
            "loss_weights.keypoint_l2": 1.5,
            "init.model_checkpoint": "outputs/knee_keypoint_0_3_4_full_finetune/best_model.pt",
        },
    },
    {
        "name": "full_softE",
        "changes": {
            "experiment.name": "knee_keypoint_0_3_4_full_softE",
            "experiment.output_dir": "outputs/knee_keypoint_0_3_4_full_softE",
            "training.num_epochs": 100,
            "training.prd_warmup_epochs": 12,
            "training.optimizer.lr": 0.0005,
            "training.label_ramp.min_teacher_prob": 0.25,
            "loss_weights.prd_class_weights": [0.04, 1.4, 1.4, 1.4],
            "loss_weights.prd_ce": 1.1,
            "network.keypoint_head.k_region": 65,
            "init.model_checkpoint": "outputs/knee_keypoint_0_3_4_full_finetune/best_model.pt",
        },
    },
]

def set_nested(cfg, path, value):
    keys = path.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value

out_dir = pathlib.Path("configs/sweep_runs")
out_dir.mkdir(parents=True, exist_ok=True)

for v in variants:
    cfg = copy.deepcopy(base)
    for k, val in v["changes"].items():
        set_nested(cfg, k, val)
    cfg_path = out_dir / f"{v['name']}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    print(cfg_path)
PY

for cfg in "$SWEEP_DIR"/*.yaml; do
  echo "=== Running $cfg ==="
  PYTHONPATH=. .venv/bin/python src/train.py --config "$cfg"
  out_dir=$(python3 - "$cfg" <<'PY'
import sys, yaml
with open(sys.argv[1], 'r') as f:
    cfg = yaml.safe_load(f)
print(cfg["experiment"]["output_dir"])
PY
)
  best_ckpt="${out_dir}/best_model.pt"
  if [ -f "$best_ckpt" ]; then
    PYTHONPATH=. .venv/bin/python scripts/evaluate_geodesic.py \
      --config "$cfg" \
      --checkpoint "$best_ckpt" \
      --split test \
      --batch-size 1 \
      --num-workers 0 \
      --device cpu \
      --output "${out_dir}/distance_metrics.json" \
      --histogram "${out_dir}/distance_hist.png" \
      --per-keypoint-histogram "${out_dir}/distance_hist_per_keypoint.png"
  else
    echo "No best_model.pt found for $cfg"
  fi
done
