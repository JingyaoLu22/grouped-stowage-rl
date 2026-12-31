#!/bin/bash
# PPO, ISQ and SRL trained directly on 200 containers with all cargo rules, gamma_B = 0.203.
# Settings follow run_baselines_rules.sh (45 boxes); learning rates were chosen there on validation
# vessels. Every run gets 100,000 assignments. PPO is also trained for 1,000,000 as a longer control.
# Finished runs are skipped. When all runs are complete, the test vessels are evaluated.
#
#     bash stow/experiments/run_train_200_rules.sh
#     JOBS=4 SEEDS="0" bash stow/experiments/run_train_200_rules.sh
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export runs=${RUNS:-runs/rules_200_trained} budget=${BUDGET:-100000} long=${LONG:-1000000}
seeds=${SEEDS:-0 1 2} ks=${KS:-4 1 2}
mkdir -p "$runs"

train() {
    method=$1 k=$2 seed=$3
    case $method in
        ppo) name=ppo_short_s$seed steps=$budget ;;
        ppolong) name=ppo_long_s$seed steps=$long ;;
        isq) lr=0.0003; [[ $k == 1 ]] && lr=0.001; name=isq_lr${lr}_k${k}_s$seed ;;
        srl) lr=0.001; name=srl_lr${lr}_k${k}_s$seed ;;
    esac
    out=$runs/$name
    [[ -f $out/summary.json ]] && return 0
    echo "$(date '+%F %T') start $name"
    common=(--set group_env.group_size="$k" --set group_env.lookahead_slots="$((4 - k))"
        --set group_env.discount_mode=per_group --set group_env.gamma=0.203 --threads 1 --out "$out")
    status=0
    case $method in
        ppo*)
            .venv/bin/python -u stow/train_p2p_baseline.py --config scenario_200_rules.yaml algo_p2p_ppo.yaml \
                --set p2p.hyperparameters.gamma=0.203 --set p2p.hyperparameters.device=cpu \
                --set p2p.total_timesteps="$steps" --set p2p.eval_every="$((steps / 10))" \
                --set p2p.seed="$seed" --threads 1 --out "$out" >"$out.log" 2>&1 || status=$? ;;
        isq)
            .venv/bin/python -u stow/train_group.py \
                --config scenario_200_rules.yaml algo_group_dqn.yaml isq_rules.yaml \
                --set dqn.total_assignments="$budget" --set dqn.eval_every="$((budget / 10))" \
                --set dqn.lr="$lr" --set dqn.seed="$seed" "${common[@]}" >"$out.log" 2>&1 || status=$? ;;
        srl)
            .venv/bin/python -u stow/train_srl.py \
                --config stow/configs/srl/{s200_rules,base,nets_rel,final,cargo_comparison}.yaml \
                --set srl.total_assignments="$budget" --set srl.buffer_size=50000 \
                --set srl.eval_every="$((budget / 10))" --set srl.log_every=2000 --set srl.lr_actor="$lr" \
                --set srl.seed="$seed" "${common[@]}" --resume >>"$out.log" 2>&1 || status=$? ;;
    esac
    echo "$(date '+%F %T') end $name exit=$status"
    return $((status != 0))
}
export -f train

failed=0
{
    for seed in $seeds; do echo "ppo 1 $seed"; echo "ppolong 1 $seed"; done
    for seed in $seeds; do for k in $ks; do echo "isq $k $seed"; echo "srl $k $seed"; done; done
} | xargs -P "${JOBS:-3}" -L 1 bash -c 'train "$@"' _ || failed=1
[[ $failed == 0 ]] || { echo "some runs failed; test not started"; exit 1; }
.venv/bin/python -u stow/experiments/test_train_200_rules.py --runs "$runs" \
    --out "${OUT:-results/rules_200_trained}" --count "${COUNT:-200}" --workers "${JOBS:-3}"
echo "$(date '+%F %T') ALL DONE"
