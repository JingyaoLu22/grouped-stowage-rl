# Frozen SRL policies on 200-container vessels

The nine final models trained on 45 containers were evaluated without training or model selection. Each actor saw four slots. K = 1, 2 and 4 required 200, 100 and 50 joint decisions, respectively, and all methods still loaded 200 boxes.

## Only container class matching

The original class-only checkpoint results were unavailable in this workspace. The following control uses the frozen cargo-trained networks in the original S2 and interleaved S5i simulators. Absent input channels are zero-filled. All length, stack mass and reefer restrictions are removed, and group compatibility is the only container selection constraint. The extra supply feature keeps its four-slot normalization. The numbers estimate transfer with constraints removed. Training directly on class-only tasks could give different results.

| Test | Cases | K = 1 | K = 2 | K = 4 |
| --- | ---: | ---: | ---: | ---: |
| 45 boxes, 8 classes, class only | 20 | 16.983 | 17.050 | 17.183 |
| 200 boxes, 12 classes, class only | 20 | 174.233 | 173.967 | 174.350 |
| Same 200-box yards with all cargo constraints | 20 | 179.850 | 179.533 | 179.683 |

On the 200-box class-only control, K = 2 minus K = 1 was −0.267 reshuffles per vessel (paired 95% interval −0.633 to +0.100). K = 4 minus K = 1 was +0.117 (−0.417 to +0.650). Both intervals include zero. Each row averages three training seeds per case. The bootstrap resamples cases 5,000 times and holds the trained models fixed.

## Larger cargo evaluation

The [S5i cargo configuration](../configs/srl/s5i_cargo.yaml) uses 8 bays, 5 rows, 5 tiers and 12 classes. For this synthetic test the stack mass limit was scaled from 54 t across three tiers to 90 t across five. A total of 22 boxes need power and 36 slots provide it. Box mass ranges from 8 to 26 t. The fixed sequence, length rule and reward are unchanged.

The computer reported a critical battery level during the run. The saved interim sample comprises 114 of 200 planned test cases. The results below cover all 1,026 complete SRL rollouts and 114 greedy rollouts on those cases. All pass independent checks for class, length, mass, power, container uniqueness and the pair count of reshuffles.

| Method | Mean reshuffles | Difference from K = 1 |
| --- | ---: | ---: |
| Original greedy | 184.465 | +6.918 |
| SRL K = 1 | 177.547 | Reference |
| SRL K = 2 | 176.953 | −0.594 |
| SRL K = 4 | 177.184 | −0.363 |

These are preliminary means. K = 2 saved about 0.33% relative to K = 1. Concurrent timings include interruptions and low-power throttling, so only decision counts are compared here.

The [completion check](../group_assign/cargo_chain.py) supports classes crossing bays and checks the full remaining load. The [inference solver](../srl_assign/co_layer.py) bounds joint scores with bipartite matching and branches on the first pick. It keeps the same additive actor objective without materializing every tuple. Small-instance tests compare with exhaustive enumeration and the original S2 masks.

The [per-case results](../../results/srl_200/cases.csv), [paired statistics](../../results/srl_200/controls.json) and [45-box control](../../results/srl_200/group_only_s2.csv) are saved locally. From the repository root, the following commands reproduce or resume the runs. The first script skips completed cargo cases, runs a separate serial timing pass, then generates a comparison figure once all 200 cases exist.

```bash
bash stow/experiments/run_srl_transfer.sh
uv run --locked python stow/experiments/eval_srl_group_only.py --scenario s2 --count 20
uv run --locked python stow/experiments/eval_srl_group_only.py --scenario s5i --count 20
uv run --locked python stow/experiments/summarize_srl_controls.py
```
