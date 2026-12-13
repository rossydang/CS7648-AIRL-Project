# New hazard in B — `2026-12-13_full`

A row of pits has gaps at both ends. The A route uses the short left gap. In World B a new pit closes the left gap, so the agent must use the far right gap.

**Question:** Can Target demos of a different goal warn the A policy about a hazard it never saw?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world new_hazard --output experiment_results/new_hazard/2026-12-13_full`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:20:27.151794+00:00 (53.9 s)
- AIRL: 56 expert episodes, own-world evaluation {'goal_rate': 0.89, 'wumpus_rate': 0.11, 'timeout_rate': 0.0, 'avg_length': 7.135, 'avg_return': 0.7186499999999999}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 56 episodes
- delta_01 / target: 10 episodes
- delta_02 / target: 11 episodes
- delta_03 / target: 11 episodes
- delta_04 / target: 10 episodes
- delta_05 / target: 20 episodes
- delta_06 / target: 11 episodes
- delta_07 / target: 10 episodes
- delta_08 / target: 10 episodes
- delta_09 / target: 12 episodes
- delta_10 / target: 11 episodes

## Goal-A success in World B (%)
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| airl | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| alpha_only | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| proposed | 66.2 | 43.4 | 41.9 | 45.5 | 52.1 | 40.6 | 50.3 | 23.4 | 54.7 | 35.2 | 45.3 |
| count_penalty | 72.4 | 49.3 | 37.6 | 67.6 | 42.2 | 43.8 | 71.0 | 44.7 | 68.3 | 42.9 | 54.0 |
| value_shift | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| pessimistic_replan | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| oracle_entropy | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| oracle_replan | 93.7 | 92.4 | 91.0 | 90.4 | 88.9 | 88.7 | 88.3 | 87.4 | 86.0 | 85.1 | 89.2 |
| airl_greedy | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=32, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=8, β=0.0 | α=16, β=0.0 | α=8, β=0.0 |
| proposed | α=2, β=32 | α=2, β=32 | α=2, β=32 | α=1, β=32 | α=2, β=32 | α=4, β=32 | α=2, β=32 | α=2, β=32 | α=2, β=32 | α=1, β=32 |
| count_penalty | α=4, β=32 | α=4, β=32 | α=2, β=8 | α=4, β=32 | α=2, β=8 | α=4, β=32 | α=4, β=32 | α=4, β=32 | α=4, β=32 | α=2, β=16 |
| value_shift | α=8, β=16 | α=16, β=0 | α=8, β=16 | α=32, β=32 | α=8, β=4 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 |
| pessimistic_replan | α=8, β=2 | α=16, β=1 | α=8, β=2 | α=16, β=0 | α=16, β=0 | α=8, β=0.5 | α=16, β=0.5 | α=16, β=1 | α=16, β=0.5 | α=8, β=0 |
| oracle_entropy | α=32, β=0 | α=16, β=32 | α=8, β=4 | α=16, β=0 | α=32, β=32 | α=8, β=1 | α=16, β=8 | α=16, β=32 | α=32, β=32 | α=32, β=32 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
_No main_plots for this run._
