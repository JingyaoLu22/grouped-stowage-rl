#!/bin/bash
# RL-D2 (diffusion), ISQ and SRL on S2 with the extra cargo rules, discounted per group with
# gamma = 0.203. Same budget, encoder width and number of slots in view for every run. RL-D2 and ISQ
# are trained with two learning rates; compare_baselines.py picks one on the validation cases. SRL
# keeps the learning rate of final.yaml, which was tuned earlier. Finished runs are skipped.
#
#     bash stow/experiments/run_baselines_rules.sh                 # seed 0
#     SEEDS="0 1 2" bash stow/experiments/run_baselines_rules.sh   # three training seeds
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export runs=runs/baselines_rules budget=${BUDGET:-100000}
mkdir -p "$runs"

train() {
    method=$1 lr=$2 k=$3 seed=$4
    out="$runs/${method}_lr${lr}_k${k}_s${seed}"
    [[ -f "$out/summary.json" ]] && return 0
    common=(--set group_env.group_size="$k" --set group_env.lookahead_slots="$((4 - k))"
        --set group_env.discount_mode=per_group --set group_env.gamma=0.203 --threads 1 --out "$out")
    if [[ $method == isq ]]; then
        .venv/bin/python -u stow/train_group.py \
            --config scenario_s2_rules.yaml algo_group_dqn.yaml isq_rules.yaml \
            --set dqn.total_assignments="$budget" --set dqn.lr="$lr" --set dqn.seed="$seed" "${common[@]}"
    else
        extra=()
        [[ $method == rld2 ]] && extra=(stow/configs/srl/diffusion.yaml)
        .venv/bin/python -u stow/train_srl.py \
            --config stow/configs/srl/{s2_rules,base,nets_rel,final,cargo_comparison}.yaml ${extra[@]+"${extra[@]}"} \
            --set srl.total_assignments="$budget" --set srl.buffer_size=50000 --set srl.eval_every=10000 \
            --set srl.log_every=2000 --set srl.lr_actor="$lr" --set srl.seed="$seed" "${common[@]}"
    fi >"$out.log" 2>&1
}
export -f train

for seed in ${SEEDS:-0}; do
    for k in 4 1; do
        for run in "rld2 0.001" "srl 0.001" "isq 0.001" "rld2 0.0003" "isq 0.0003"; do
            echo "$run $k $seed"
        done
    done
done | xargs -P "${JOBS:-6}" -L 1 bash -c 'train "$@"' _
