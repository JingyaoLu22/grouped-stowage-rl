# Does joint assignment improve Structured RL?

For this S2 pilot, committing two or four slots together reduced the time to simulate a vessel. Neither group size reduced the average reshuffle count relative to committing one slot at a time. **K = 2** gave a 36% reduction in median runtime with a small, uncertain cost difference. **K = 4** reduced median runtime by 44% but averaged 0.127 more reshuffles per vessel.

## Matched comparison

Here K is the number of consecutive slots decided jointly. The eight pre-stow container classes remain unchanged. The fixed sequencer still fills all 45 positions one at a time. The Structured RL actor scores container-slot pairs, the combinatorial optimization layer maximizes their total score over feasible tuples, and the critic evaluates the joint action. The environment counts the actual reshuffles after committing each group.

| K | Visible slots | Decisions per vessel | Mean reshuffles | Difference from K = 1 | Paired 95% interval | Median runtime |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 + 3 future | 45 | 17.483 | Reference | — | 37.6 ms |
| 2 | 2 + 2 future | 23 | 17.515 | +0.032 | −0.038 to +0.100 | 24.2 ms |
| 4 | 4 + 0 future | 12 | 17.610 | +0.127 | +0.025 to +0.227 | 21.2 ms |

All 1,800 rollouts finished with legal assignments. Feasibility follows from checking that each group leaves a complete loading possible. The check enumerates legal tuples for small groups, with no reshuffle costs or reference assignment available to the solver. Each K has the same four-slot context. Indicators of group membership and the joint action set vary with K.

The final checkpoints gave the following means on the same 200 test scenarios per training seed.

| Training seed | K = 1 | K = 2 | K = 4 |
| ---: | ---: | ---: | ---: |
| 0 | 17.485 | 17.515 | 17.670 |
| 1 | 17.460 | 17.485 | 17.515 |
| 2 | 17.505 | 17.545 | 17.645 |

Across the 600 matched comparisons with K = 1, K = 4 won 124, tied 286 and lost 190. The [earlier cargo benchmark](CARGO.md) put the MILP optimum at 16.430 for these cases, leaving roughly one reshuffle of headroom per vessel at K = 1. Its PPO policies use different observations, training budgets and networks and are outside the controlled K comparison.

## Scope and reproducibility

- The [S2 scenario](../configs/srl/s2_cargo.yaml) retains group and length constraints, a 54 t stack limit, five active reefers and eight powered slots. These are synthetic inputs. The exact feasibility search assumes three tiers and groups confined to one bay. Larger K can make enumeration expensive.
- The [CPU configuration](../configs/srl/cargo_comparison.yaml) uses the repository's relational SRL actor and critic with a smaller encoder and training budget than the default. Each run used 16,855 actor parameters, 28,680 critic parameters, 18,000 physical assignments, 400 episodes and 4,275 gradient updates. The algorithm learned group reward with an undiscounted return. The number of group transitions differs with K.
- Training seeds 0, 1 and 2 control independent runs. Within a training seed, all K values see the same training cases drawn from 0–999,999. Monitoring used 1,000,000–1,000,019. The evaluation used final checkpoints and test seeds 2,000,000–2,000,199.
- The 95% intervals resample paired test cases 5,000 times after averaging differences across the three training seeds. They describe scenario uncertainty conditional on these three runs. An interval crossing zero does not establish equivalence.
- The serial timing pass interleaved all nine models on 30 shared test cases after warm-up. It includes reset, observation construction, feasibility search, policy inference and simulator transitions. Replay matched the original test costs. Timings refer to this machine and measure computational work. All policies still perform 45 physical loads.

Run from the repository root. The training script reuses completed runs under `runs/srl_cargo/`.

```bash
uv run --locked python stow/tests/test_srl_cargo.py
for seed in 0 1 2; do bash stow/experiments/run_srl_cargo.sh "$seed"; done
bash stow/experiments/eval_srl_cargo.sh
```

[Figure](../../results/srl_cargo/comparison.pdf) · [Paired cases](../../results/srl_cargo/paired_test.csv) · [Timing replays](../../results/srl_cargo/serial_timing.csv) · [Summary](../../results/srl_cargo/comparison.json)
