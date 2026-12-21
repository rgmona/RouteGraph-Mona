#!/usr/bin/env bash
# Ablations (Tab. 3, Minet and MinetV2) and graph construction (Tab. 5, MinetV2), Swin-B, 3 seeds each.
# Usage: bash scripts/reproduce_ablation.sh [output_dir]
set -euo pipefail
OUT=${1:-runs/ablation}
run() {  # run <name> <config> [extra flags...]
  local name=$1 cfg=$2; shift 2
  for seed in 0 666 2026; do
    python tools/train.py --config "$cfg" --seed "$seed" --run-dir "$OUT/$name/seed_$seed" "$@"
  done
}
for ds in minet minetv2; do
  CFG=configs/routegraph_mona/${ds}_swin_b.yaml
  run "tab3_${ds}_mona"             "$CFG" --method mona
  run "tab3_${ds}_router"           "$CFG" --method mona_router
  run "tab3_${ds}_router_anchor"    "$CFG" --no-graph-loss
  run "tab3_${ds}_router_margin"    "$CFG" --no-anchor-loss
  run "tab3_${ds}_routegraph_mona"  "$CFG"
done
CFG=configs/routegraph_mona/minetv2_swin_b.yaml
run tab5_uniform_graph "$CFG" --graph-update uniform
run tab5_random_graph  "$CFG" --graph-update random
# "No Graph" = tab3_minetv2_router_anchor; "Online" = tab3_minetv2_routegraph_mona.
python tools/summarize.py "$OUT"
