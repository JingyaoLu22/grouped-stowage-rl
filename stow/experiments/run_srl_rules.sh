#!/bin/bash
# SRL with K = 1 and K = 4 on S2 with the extra cargo rules (cargo_rules.py), discounted per group
# with gamma = 0.203, one training seed, the CPU budget of the cargo comparison. Then compare with
# the MILP optimum on the 200 test cases.
#
#     bash stow/experiments/run_srl_rules.sh [seed]
set -eu
cd "$(dirname "$0")/../.."
seed=${1:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runs=runs/srl_rules
mkdir -p "$runs"
for k in 1 4; do
    out="$runs/g0.203_k${k}_s${seed}"
    [[ -f "$out/summary.json" ]] && continue
    uv run --locked python -u stow/train_srl.py \
        --config stow/configs/srl/{s2_rules,base,nets_rel,final,cargo_comparison}.yaml \
        --set group_env.group_size="$k" --set group_env.lookahead_slots="$((4 - k))" \
        --set group_env.discount_mode=per_group --set group_env.gamma=0.203 \
        --set srl.seed="$seed" --threads 1 --out "$out" >"$out.log" 2>&1 &
done
wait
uv run --locked python stow/experiments/compare_rules.py --runs "$runs"/g0.203_k{1,4}_s"$seed" \
    --out results/srl_rules
