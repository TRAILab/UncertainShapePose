#!/usr/bin/env bash
# README demo (scene0568_00) without a display, then our own evaluation.
# VIEWS (10) and SEED (1) can be set; results go to $OUT.
set -euo pipefail
out="${OUT:-/output}/v${VIEWS:-10}_s${SEED:-1}"
mkdir -p "$out"
cd /opt/app
status=0
xvfb-run -a -s "-screen 0 1280x1024x24" python run_system.py \
  --config configs/config_scannet.json \
  --sequence_dir ./data/dataset/scannet_mini \
  --save_root "$out" --scene_name scene0568_00 \
  --view_num "${VIEWS:-10}" --random_seed "${SEED:-1}" 2>&1 | tee "$out/run.log" || status=$?
echo "[demo] run_system.py exit code: $status"
[ "$status" -eq 0 ] || { echo "[demo] RESULT: FAIL"; exit 1; }
PYTHONPATH=/opt/app python docker/evaluate.py "$out" ./data/dataset/scannet_mini/data | tee "$out/evaluation.txt"
