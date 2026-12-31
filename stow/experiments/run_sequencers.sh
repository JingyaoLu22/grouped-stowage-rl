#!/bin/bash
# Sequencer experiment: trains the mixed and specialised (layer-side, column, column-side) runs, then compares them
# with the zero-shot runs of run_baselines_rules.sh, which were trained on the default sequence (layer).
# K = 4, same settings as there, with the learning rate selected on its validation cases. Finished runs
# are skipped. Run run_baselines_rules.sh with the same SEEDS first.
#
#     bash stow/experiments/run_sequencers.sh                 # seed 0
#     SEEDS="0 1 2" bash stow/experiments/run_sequencers.sh   # three training seeds
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export runs=${RUNS:-runs/sequencers} budget=${BUDGET:-100000}
methods=("isq 0.0003" "rld2 0.0003" "srl 0.001")

train() {
    sequencer=$1 method=$2 lr=$3 seed=$4
    out="$runs/$sequencer/${method}_lr${lr}_k4_s${seed}"
    [[ -f "$out/summary.json" ]] && return 0
    mkdir -p "$runs/$sequencer"
    common=(--set group_env.group_size=4 --set group_env.lookahead_slots=0
        --set group_env.discount_mode=per_group --set group_env.gamma=0.203
        --set environment.cargo.sequencer="$sequencer" --threads 1 --out "$out")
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
    for sequencer in mixed layer-side column column-side; do
        for run in "${methods[@]}"; do echo "$sequencer $run $seed"; done
    done
done | xargs -P "${JOBS:-6}" -L 1 bash -c 'train "$@"' _

compare=()
for seed in ${SEEDS:-0}; do
    for run in "${methods[@]}"; do
        name="${run/ /_lr}_k4_s${seed}"
        compare+=("runs/baselines_rules/$name" "$runs"/{mixed,layer-side,column,column-side}/"$name")
    done
done
.venv/bin/python stow/experiments/compare_sequencers.py --runs "${compare[@]}" \
    --count "${COUNT:-200}" --out "${OUT:-results/sequencers}"
