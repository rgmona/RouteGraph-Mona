#!/usr/bin/env bash
# Train RouteGraph-Mona in all six main settings (Tab. 1), 3 seeds each.
# Usage: bash scripts/reproduce_main.sh [output_dir]
set -euo pipefail
OUT=${1:-runs/main}
for cfg in configs/routegraph_mona/*.yaml; do
  name=$(basename "$cfg" .yaml)
  for seed in 0 666 2026; do
    python tools/train.py --config "$cfg" --seed "$seed" --run-dir "$OUT/$name/seed_$seed"
  done
done
python tools/summarize.py "$OUT"
