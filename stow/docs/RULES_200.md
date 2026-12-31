# Transfer to 200 containers with the S2 cargo rules

The [200-container scenario](../configs/group/scenario_200_rules.yaml) uses a full yard and a vessel of 10 bays, 5 rows and 4 tiers each. The 39 discharge classes follow the S2 size pattern. There are 38 classes of 5 boxes and a final class of 10. Every class lies within one vessel bay. The eight classes on the original 45-box S2 vessel are unchanged.

Each stack has a 72 t limit, preserving 18 t per tier. Counts scale approximately with the number of containers. There are 22 active reefers, 36 powered positions, 13 pallet-wide boxes, 36 wide positions, 9 deck-only boxes and 9 hold-only boxes. The S2 fractions and rules for high cubes, slot weight classes, vertical mass order, container length and discharge priorities still apply. The inputs are synthetic.

## What the comparison measures

All methods use the same test seeds, 3,000,000 through 3,000,199. Each method loads 200 containers per test case. The models are the final seed-0 ISQ, RL-D² and SRL checkpoints trained on 45 containers. The learning rates were selected on the original validation set. A policy with group size 1 sees three further slots, while a policy with group size 4 sees the four slots it must fill. No test cases were used for model selection.

The main table uses the default layer order. The other-order table averages layer-side, column and column-side with equal weight. Zero-shot refers to training on layer only, mixed uses all four orders during training, and specialised uses the target order. All three are transfers from 45 to 200 boxes. Each order has its own full MILP optimum. The gap is the mean number of additional reshuffles per vessel. The optimal rate counts exact matches to the case-specific optimum. Bootstrap comparisons use 5,000 resamples of the 200 case IDs. This measures variability across test cases for the given checkpoints.

The full MILP optimises all 200 positions jointly. Group-based MILP optimises reshuffles up to the end of each window and commits those choices, with feasibility constraints for the remaining positions. Ties can affect later windows. The solver splits each window at bay boundaries while retaining the original global window endpoints. A complete bay removes a fixed set of boxes. Every box picked in a partial bay is charged for all boxes above it that leave in later bays, as well as the within-bay pairs. See [the solver](../group_assign/bay_milp.py). The verifier also solves the entire 200-slot problem in one model with presolve turned off. Every completed plan is checked against the simulator's cargo constraints and its reshuffle count.

## Reproduce

Run from the repository root with the original `results/baselines_rules/summary.json` and seed-0 checkpoints in `runs/baselines_rules/` and `runs/sequencers/`. The comparison and verifier resume saved cases. To run independently of existing outputs, pass the same fresh `--out` folder to all commands.

```bash
.venv/bin/python stow/experiments/compare_200_rules.py
.venv/bin/python stow/experiments/verify_200_rules.py
.venv/bin/python stow/experiments/report_200_rules.py
.venv/bin/python stow/experiments/compare_200_rules.py --other-orders
.venv/bin/python stow/experiments/verify_200_rules.py --other-orders
.venv/bin/python stow/experiments/report_200_rules.py --other-orders
```

[Default-order results](../../results/rules_200/comparison.csv) and [other-order results](../../results/rules_200/comparison_other.csv) have adjacent JSON summaries with paired differences. Raw results live in the same folder. The SRL scenario overlay is [s200_rules.yaml](../configs/srl/s200_rules.yaml).

## Other layouts

For the existing 8 × 5 × 5 vessel with 12 classes crossing bays, [scenario_s5i_rules.yaml](../configs/group/scenario_s5i_rules.yaml) enables a separate completion check. It uses assignment MILPs over connected classes and stacks. The simulator and greedy inference can query it one position at a time. This layout is separate from the 39-class benchmark, which enumerates legal four-tier stacks within each bay. The original [S5i cargo configuration](../configs/srl/s5i_cargo.yaml) retains its length, mass and power rules.
