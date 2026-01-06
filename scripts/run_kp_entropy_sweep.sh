#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTHONPATH="${PYTHONPATH:-.}"

configs=(
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_001.yaml"
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002.yaml"
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_005.yaml"
)

for cfg in "${configs[@]}"; do
  echo "=== TRAIN ${cfg} ==="
  "${PYTHON_BIN}" src/train.py --config "${cfg}"
  out_dir="$("${PYTHON_BIN}" - <<PY
import yaml
print(yaml.safe_load(open("${cfg}"))["experiment"]["output_dir"])
PY
)"
  echo "=== EVAL (VAL) ${out_dir} ==="
  "${PYTHON_BIN}" src/eval_keypoints.py --config "${cfg}" --checkpoint "${out_dir}/best_model.pt" --split val \
    --output "${out_dir}/eval/val_metrics.json" --histogram "${out_dir}/eval/val_hist.png"
  echo "=== EVAL (TEST) ${out_dir} ==="
  "${PYTHON_BIN}" src/eval_keypoints.py --config "${cfg}" --checkpoint "${out_dir}/best_model.pt" --split test \
    --output "${out_dir}/eval/test_metrics.json" --histogram "${out_dir}/eval/test_hist.png"
done

echo "Done."

