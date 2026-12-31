#!/bin/bash
# Keep the four data partitions stable so each worker can resume at a case boundary.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
workers=4
out=results/srl_200
mkdir -p "$out"
for ((i = 0; i < workers; i++)); do
    uv run --locked python -u stow/experiments/eval_srl_transfer.py --workers "$workers" --shard "$i" | tee "$out/part_$i.log"
done
uv run --locked python stow/experiments/eval_srl_transfer.py --timing
uv run --locked python stow/experiments/report_srl_transfer.py --workers "$workers"
