#!/bin/bash
# Train all nine final checkpoints and run the paired S2 test.
set -eu
cd "$(dirname "$0")/../.."
runs=${1:-runs/s2_cargo}
results=${2:-results/s2_cargo}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

uv run --locked python stow/tests/test_cargo.py
for seed in 0 1 2; do
    for variant in mlp shared hidden; do
        settings=(--set "p2p.seed=$seed")
        if [[ "$variant" = hidden ]]; then
            settings+=(--set p2p.policy=shared --set environment.cargo_features=false)
        else
            settings+=(--set "p2p.policy=$variant")
        fi
        uv run --locked python stow/train_p2p_baseline.py \
            --config scenario_s2_cargo.yaml algo_cargo_ppo.yaml "${settings[@]}" \
            --threads 1 --out "$runs/${variant}_${seed}"
    done
done
uv run --locked python stow/experiments/eval_cargo.py --runs "$runs" --out "$results"
uv run --locked python stow/experiments/plot_cargo.py --runs "$runs" --out "$results"
