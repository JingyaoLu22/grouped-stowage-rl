# Fixed-sequence STOW with stack mass and reefer power limits

On 200 held-out S2 cases, MaskablePPO with a shared candidate scorer averaged **17.05 reshuffles** per ship. That saved 2.76 moves relative to the existing greedy policy. A simple rule using the same demand windows averaged **16.84**, so the experiment does not establish an RL advantage over that rule.

## What the simulator models

The [scenario](../configs/group/scenario_s2_cargo.yaml) extends S2 with two constraints from the existing feature pilot. The parameters are synthetic experimental choices. They do not represent certified vessel limits.

- **Gross mass** ranges from 8 to 26 tonnes per container. Each placement consumes its actual mass from its vessel stack's 54-tonne capacity. There is no separate weight class, adjacent-tier weight order or stability calculation.
- **Reefer power** is required for 5 of the 45 containers. Eight slots have power. A box that needs no power can take a powered slot if the remaining load still fits.
- The simulator uses the fixed bay, tier, row sequence by default (`cargo.sequencer` selects another one, see [run_sequencers.sh](../experiments/run_sequencers.sh)), eight groups and one length per vessel stack. A 40 ft container occupies one abstract slot. Selecting a buried box costs one reshuffle for each box above it. Those boxes slide down in the same yard stack. Reward is the negative of that count.

A random feasible plan generates the masses and plugs. Neither the policy nor the feasibility check sees that plan. The [action mask](../group_assign/cargo.py) enumerates legal three-tier stacks and checks whether the unfinished stacks can be filled with disjoint sets of boxes. This works independently per bay because all slots of any given group lie in one bay in S2. It does not optimize retrieval order. The PPO comparison below uses point-to-point actions. See the [Structured RL comparison](SRL_CARGO.md) for joint assignments at K = 1, 2 and 4.

The [observation](../envs/stowage_cargo.py) has one row per yard coordinate. Each legal row includes the counts above and below, the counts that might be retrieved before the candidate's last compatible slot, length, mass, power demand, current plug availability, stack capacity and progress. The demand-window counts approximate future flexibility using group and plug compatibility. The mask checks full feasibility.

## Paired test results

| Policy | Mean reshuffles | Mean above optimum | Plans attaining optimum |
| --- | ---: | ---: | ---: |
| Random legal action | 22.64 | 6.21 | 0.0% |
| Original greedy | 19.82 | 3.39 | 2.5% |
| MaskablePPO with a flat MLP | 18.93 | 2.50 | 7.2% |
| MaskablePPO with a shared scorer | 17.05 | 0.62 | 55.0% |
| Shared scorer with cargo inputs hidden | 17.00 | 0.57 | 58.8% |
| Demand-window rule | 16.84 | 0.41 | 68.0% |
| MILP optimum | 16.43 | 0.00 | 100.0% |

All masked policies completed every case. The separate greedy diagnostic kept the original size lookahead but checked mass and power only at the current slot. It completed **10 of 200** cases. The full mask accounts for the completion guarantee. In the shared PPO runs, 38.8% of steps offered just one legal action.

The original greedy policy minimizes immediate reshuffles, breaking ties by tier, bay and row. The demand-window rule first minimizes the number of boxes above that might be retrieved before the candidate's last slot. It then maximizes the analogous count below and breaks ties by actual counts above and below, then yard index.

The shared scorer reduced reshuffles relative to original greedy by **2.76** per case (paired 95% interval 2.56 to 2.97). It cost **0.21** more than the demand-window rule (0.13 to 0.29). Hiding cargo inputs kept the constraints and removed mass, power, capacity and the plug adjustment to demand windows. The difference between visible and hidden inputs was **+0.055** (−0.008 to +0.123). These experiments show no clear additional benefit from exposing those attributes on top of the mask.

## Protocol and reproduction

Each PPO variant used seeds 0, 1 and 2, with 50,400 steps per run and the [same training parameters](../configs/group/algo_cargo_ppo.yaml). Training instances came from seeds 0–999,999. Validation used 1,000,000–1,000,049. Test used 2,000,000–2,000,199. Test scores use deterministic actions from final checkpoints. Each test case has one random baseline rollout. The MILP solved all cases to optimality and each optimal plan replayed in the simulator at the same cost.

For paired comparisons, first average the three PPO scores within each case. Then resample the 200 cases with replacement 2,000 times. Intervals describe uncertainty across scenarios conditional on these training runs. The optimal-plan percentages pool all rollouts, including the 600 per PPO variant.

From the repository root, run the tests, train nine policies and regenerate the comparison with the following command. The two optional arguments select fresh directories to preserve the original run.

```bash
bash stow/experiments/run_cargo.sh runs/s2_cargo_repeat results/s2_cargo_repeat
```

The existing checkpoints and validation curves are under `runs/s2_cargo/<variant>_<seed>/`. Regenerate the test table and figure from those checkpoints with the following commands.

```bash
uv run --locked python stow/experiments/eval_cargo.py
uv run --locked python stow/experiments/plot_cargo.py
```

The [test CSV](../../results/s2_cargo/test.csv) contains one row per case. Columns ending in `_forced` count steps with a single legal action. The `local_loaded` column counts boxes loaded by the current-slot diagnostic. The [summary](../../results/s2_cargo/summary.json) lists paired differences as mean, lower and upper bounds. The [figure](../../results/s2_cargo/comparison.pdf) separates validation from the held-out comparison.
