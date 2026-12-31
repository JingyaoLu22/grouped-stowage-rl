#!/bin/bash
# SCEN selects the scenario. EXTRA optionally adds a final overlay such as final.yaml.
set -eu

if (( $# < 4 )); then
    echo "Usage: $0 NAME NETS GROUP_SIZE SEED [key=value ...]" >&2
    exit 2
fi

cd "$(dirname "$0")/.."
name=$1
nets=$2
size=$3
seed=$4
shift 4

output="runs/srl/$name"
if [[ -f "$output/summary.json" ]]; then
    echo "$name already finished"
    exit 0
fi

configs=(
    "stow/configs/srl/${SCEN:-s2}.yaml"
    stow/configs/srl/base.yaml
    "stow/configs/srl/nets_$nets.yaml"
)
if [[ -n "${EXTRA:-}" ]]; then
    configs+=("stow/configs/srl/$EXTRA")
fi
settings=(--set "group_env.group_size=$size" --set "srl.seed=$seed")
for item in "$@"; do
    settings+=(--set "$item")
done

mkdir -p runs/srl/logs
exec uv run --locked python stow/train_srl.py \
    --config "${configs[@]}" "${settings[@]}" \
    --out "$output" --resume >> "runs/srl/logs/$name.log" 2>&1
