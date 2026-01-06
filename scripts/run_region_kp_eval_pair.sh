#!/usr/bin/env bash
set -euo pipefail

# Run with: `bash scripts/run_region_kp_eval_pair.sh`
# (Do NOT run with python.)

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
CHECKPOINT="${1:-outputs/knee_right_clean_large_hit_kpft_entropy_002/best_model.pt}"

CONFIGS=(
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002.yaml"
  "configs/sweep_runs/knee_right_clean_large_hit_kpft_entropy_002_ablate_topk20_k400.yaml"
)

echo "Checkpoint: ${CHECKPOINT}"
echo "Python: ${PYTHON_BIN}"

for CONFIG in "${CONFIGS[@]}"; do
  OUT_DIR="$(
    PYTHONPATH=. "${PYTHON_BIN}" - <<PY
from src.utils.config import load_yaml_config
cfg = load_yaml_config("${CONFIG}")
print(cfg["experiment"]["output_dir"])
PY
  )"

  echo
  echo "=== ${CONFIG} ==="
  echo "Output: ${OUT_DIR}"

  mkdir -p "${OUT_DIR}/eval"

  PYTHONPATH=. "${PYTHON_BIN}" scripts/evaluate_region_hit_rate.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --split val \
    --region-source fine \
    --threshold 0.05 \
    --output "${OUT_DIR}/eval/region_hit_rate_val.json"

  PYTHONPATH=. "${PYTHON_BIN}" scripts/evaluate_region_hit_rate.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --split test \
    --region-source fine \
    --threshold 0.05 \
    --output "${OUT_DIR}/eval/region_hit_rate_test.json"

  PYTHONPATH=. "${PYTHON_BIN}" src/eval_keypoints.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --split val \
    --output "${OUT_DIR}/eval/val_metrics.json" \
    --histogram "${OUT_DIR}/eval/val_hist.png"

  PYTHONPATH=. "${PYTHON_BIN}" src/eval_keypoints.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --split test \
    --output "${OUT_DIR}/eval/test_metrics.json" \
    --histogram "${OUT_DIR}/eval/test_hist.png"

  echo "--- Summary (${CONFIG}) ---"
  cat "${OUT_DIR}/eval/region_hit_rate_val.json" | "${PYTHON_BIN}" -m json.tool | rg -n "\"hit_rate\"|\"counts\"" || true
  cat "${OUT_DIR}/eval/region_hit_rate_test.json" | "${PYTHON_BIN}" -m json.tool | rg -n "\"hit_rate\"|\"counts\"" || true
  cat "${OUT_DIR}/eval/val_metrics.json" | "${PYTHON_BIN}" -m json.tool || true
  cat "${OUT_DIR}/eval/test_metrics.json" | "${PYTHON_BIN}" -m json.tool || true
done

echo
echo "Done."
