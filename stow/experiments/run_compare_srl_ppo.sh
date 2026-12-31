#!/bin/bash
# Train SRL (K = 1, 2, 4) and three point-to-point PPO variants on S2 cargo, then compare them
# on the 200 held-out cases. Finished runs under runs/verify_cargo are reused.
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runs=runs/verify_cargo
mkdir -p "$runs"

train() { # NAME COMMAND...
    local out="$runs/$1"
    shift
    if [[ -f "$out/summary.json" ]]; then
        echo "Skipping completed $out"
        return
    fi
    "$@" --threads 1 --out "$out" >"$out.log" 2>&1 || { tail -30 "$out.log"; exit 1; }
    tail -1 "$out.log"
}

for seed in 0 1 2; do
    for k in 1 2 4; do
        train "srl_k${k}_s${seed}" uv run --locked python -u stow/train_srl.py \
            --config stow/configs/srl/{s2_cargo,base,nets_rel,final,cargo_comparison}.yaml \
            --set group_env.group_size="$k" --set group_env.lookahead_slots="$((4 - k))" --set srl.seed="$seed"
    done
    # yunqi: the unchanged MaskablePPO defaults. mlp and shared: the cargo PPO settings.
    train "yunqi_$seed" uv run --locked python stow/train_p2p_baseline.py \
        --config scenario_s2_cargo.yaml algo_p2p_ppo.yaml \
        --set p2p.seed="$seed" --set p2p.hyperparameters.device=cpu
    for variant in mlp shared; do
        train "${variant}_$seed" uv run --locked python stow/train_p2p_baseline.py \
            --config scenario_s2_cargo.yaml algo_cargo_ppo.yaml \
            --set p2p.seed="$seed" --set p2p.policy="$variant"
    done
done
uv run --locked python stow/experiments/compare_srl_ppo.py
