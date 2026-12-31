#!/bin/bash
# Train and test SRL (K = 1, 2, 4) on S2 with classes only and with container lengths, using the
# budget and data splits of the cargo comparison. Then compare with the cargo runs, which
# run_compare_srl_ppo.sh and group_milp.py must have produced first.
set -eu
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
runs=runs/verify_levels
mkdir -p "$runs"
for level in s2 s2_size; do
    trained=()
    for seed in 0 1 2; do
        for k in 1 2 4; do
            out="$runs/${level}_k${k}_s${seed}"
            trained+=("$out")
            if [[ -f "$out/summary.json" ]]; then
                continue
            fi
            uv run --locked python -u stow/train_srl.py \
                --config stow/configs/srl/{"$level",base,nets_rel,final,cargo_comparison}.yaml \
                --set group_env.group_size="$k" --set group_env.lookahead_slots="$((4 - k))" \
                --set srl.seed="$seed" \
                --set 'instances.val={mode: range, start: 1000000, count: 20}' \
                --set 'instances.eval={mode: range, start: 2000000, count: 200}' \
                --threads 1 --out "$out" >"$out.log" 2>&1 || { tail -30 "$out.log"; exit 1; }
        done
    done
    # Keep this order: compare_levels.py reads the rows by method name.
    uv run --locked python stow/eval_srl.py --runs "${trained[@]}" \
        --split test --checkpoint model.pt --out "results/verify_levels/$level"
done
uv run --locked python stow/experiments/compare_levels.py
