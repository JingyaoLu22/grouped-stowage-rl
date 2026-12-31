#!/bin/bash
# Benchmark only the final checkpoints, then run a serial, interleaved timing pass.
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for seed in 0 1 2; do
    for k in 1 2 4; do
        variant="k${k}_s${seed}"
        uv run --locked python stow/eval_srl.py --runs "runs/srl_cargo/$variant" \
            --split test --checkpoint model.pt --out "results/srl_cargo/$variant"
    done
done
uv run --locked python stow/experiments/compare_srl_cargo.py
