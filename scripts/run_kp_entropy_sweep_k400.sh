#!/usr/bin/env bash
set -euo pipefail

# Run with: `bash scripts/run_kp_entropy_sweep_k400.sh`
# (Do NOT run with python.)

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTHONPATH="${PYTHONPATH:-.}"

configs=(
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_k400_entropy_003.yaml"
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_k400_entropy_005.yaml"
)

for cfg in "${configs[@]}"; do
  echo
  echo "=== TRAIN ${cfg} ==="
  "${PYTHON_BIN}" src/train.py --config "${cfg}"

  out_dir="$("${PYTHON_BIN}" - <<PY
import yaml
print(yaml.safe_load(open("${cfg}"))["experiment"]["output_dir"])
PY
)"

  mkdir -p "${out_dir}/eval"

  echo "=== EVAL REGION HIT-RATE (VAL) ${out_dir} ==="
  "${PYTHON_BIN}" scripts/evaluate_region_hit_rate.py --config "${cfg}" --checkpoint "${out_dir}/best_model.pt" \
    --split val --region-source fine --threshold 0.05 --output "${out_dir}/eval/region_hit_rate_val.json"

  echo "=== EVAL REGION HIT-RATE (TEST) ${out_dir} ==="
  "${PYTHON_BIN}" scripts/evaluate_region_hit_rate.py --config "${cfg}" --checkpoint "${out_dir}/best_model.pt" \
    --split test --region-source fine --threshold 0.05 --output "${out_dir}/eval/region_hit_rate_test.json"

  echo "=== EVAL KEYPOINTS (VAL) ${out_dir} ==="
  "${PYTHON_BIN}" src/eval_keypoints.py --config "${cfg}" --checkpoint "${out_dir}/best_model.pt" --split val \
    --output "${out_dir}/eval/val_metrics.json" --histogram "${out_dir}/eval/val_hist.png"

  echo "=== EVAL KEYPOINTS (TEST) ${out_dir} ==="
  "${PYTHON_BIN}" src/eval_keypoints.py --config "${cfg}" --checkpoint "${out_dir}/best_model.pt" --split test \
    --output "${out_dir}/eval/test_metrics.json" --histogram "${out_dir}/eval/test_hist.png"
done

echo
echo "Done."

