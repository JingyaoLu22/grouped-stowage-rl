#!/bin/bash
# Does the group size matter once the return is discounted between groups? SRL on S2 (classes only)
# with K = 1, 4, 16. Inside a group the discount is 1 and each commit multiplies by gamma, so K = 1
# discounts every assignment. gamma = 1 is the undiscounted control.
#
#     bash stow/experiments/run_gamma_groups.sh
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runs=runs/srl_gamma
mkdir -p "$runs"

train() {
    gamma=$1 k=$2 seed=$3
    out="$runs/g${gamma}_k${k}_s${seed}"
    [[ -f "$out/summary.json" ]] && return 0
    uv run --locked python -u stow/train_srl.py \
        --config stow/configs/srl/{s2,base,nets_rel,final}.yaml \
        --set group_env.group_size="$k" --set group_env.discount_mode=per_group \
        --set group_env.gamma="$gamma" --set srl.seed="$seed" \
        --threads 1 --out "$out" --resume >>"$out.log" 2>&1
}
export -f train
export runs

for gamma in 0.203 0.9 1.0; do
    for k in 1 4 16; do
        for seed in 0 1 2; do
            echo "$gamma $k $seed"
        done
    done
done | xargs -P "${JOBS:-7}" -L 1 bash -c 'train "$0" "$1" "$2"'

for gamma in 0.203 0.9 1.0; do
    trained=()
    for k in 1 4 16; do
        for seed in 0 1 2; do
            trained+=("$runs/g${gamma}_k${k}_s${seed}")
        done
    done
    uv run --locked python stow/eval_srl.py --runs "${trained[@]}" \
        --split test --checkpoint model.pt --out "results/srl_gamma/g$gamma"
done
