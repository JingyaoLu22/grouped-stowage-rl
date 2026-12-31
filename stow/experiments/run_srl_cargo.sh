#!/bin/bash
# Train one or more matched sizes for one training seed.
set -eu
cd "$(dirname "$0")/../.."
seed=${1:-0}
if (( $# > 0 )); then shift; fi
if (( $# == 0 )); then set -- 1 2 4; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs/srl_cargo
for k in "$@"; do
    out="runs/srl_cargo/k${k}_s${seed}"
    if [[ -f "$out/summary.json" ]]; then
        echo "Skipping completed $out"
        continue
    fi
    uv run --locked python -u stow/train_srl.py \
        --config stow/configs/srl/{s2_cargo,base,nets_rel,final,cargo_comparison}.yaml \
        --set group_env.group_size="$k" --set group_env.lookahead_slots="$((4-k))" \
        --set srl.seed="$seed" --threads 1 --out "$out" >"$out.log" 2>&1 || { tail -30 "$out.log"; exit 1; }
    tail -1 "$out.log"
done
