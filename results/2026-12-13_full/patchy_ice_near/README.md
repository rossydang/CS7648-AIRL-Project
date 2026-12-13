# Patchy ice (ice next to pits) — `2026-12-13_full`

World A has uniform low slip. In World B some cells are icy (slip 0.5): Ice covers the cells next to pits, so high entropy really is dangerous.

**Question:** Does the entropy penalty help when uncertainty and danger coincide?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world patchy_ice_near --output experiment_results/patchy_ice_near/2026-12-13_full`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:20:55.633050+00:00 (82.3 s)
- AIRL: 52 expert episodes, own-world evaluation {'goal_rate': 0.76, 'wumpus_rate': 0.24, 'timeout_rate': 0.0, 'avg_length': 13.58, 'avg_return': 0.39419999999999994}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 52 episodes
- delta_01 / target: 14 episodes
- delta_02 / target: 20 episodes
- delta_03 / target: 21 episodes
- delta_04 / target: 26 episodes
- delta_05 / target: 23 episodes
- delta_06 / target: 16 episodes
- delta_07 / target: 12 episodes
- delta_08 / target: 18 episodes
- delta_09 / target: 24 episodes
- delta_10 / target: 29 episodes

## Goal-A success in World B (%)
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 84.8 | 78.5 | 73.2 | 68.9 | 63.9 | 58.8 | 52.6 | 48.5 | 42.6 | 38.0 | 61.0 |
| airl | 67.3 | 62.0 | 58.1 | 54.5 | 48.9 | 44.6 | 41.7 | 36.1 | 32.0 | 30.2 | 47.5 |
| alpha_only | 84.6 | 80.0 | 73.6 | 68.1 | 63.5 | 58.0 | 52.8 | 50.4 | 46.0 | 41.4 | 61.8 |
| proposed | 86.3 | 80.0 | 73.7 | 68.0 | 66.9 | 58.2 | 52.8 | 50.6 | 45.5 | 42.7 | 62.5 |
| count_penalty | 85.3 | 80.0 | 77.7 | 67.9 | 64.7 | 61.7 | 52.8 | 50.9 | 45.8 | 41.7 | 62.8 |
| value_shift | 85.4 | 80.0 | 73.6 | 68.3 | 62.5 | 57.9 | 52.8 | 49.8 | 46.8 | 41.1 | 61.8 |
| pessimistic_replan | 83.9 | 77.0 | 78.9 | 48.0 | 64.3 | 60.1 | 54.9 | 52.3 | 45.6 | 41.5 | 60.6 |
| oracle_entropy | 88.2 | 84.5 | 80.3 | 74.9 | 71.2 | 67.7 | 61.9 | 58.3 | 54.7 | 49.3 | 69.1 |
| oracle_replan | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 99.7 | 99.9 |
| airl_greedy | 85.9 | 80.5 | 73.6 | 68.5 | 64.1 | 59.2 | 54.1 | 50.2 | 46.3 | 42.6 | 62.5 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=16, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=16, β=0.0 | α=8, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=32, β=0.0 | α=32, β=0.0 |
| proposed | α=32, β=16 | α=64, β=0 | α=32, β=2 | α=32, β=0.5 | α=16, β=32 | α=64, β=8 | α=16, β=0 | α=32, β=32 | α=16, β=1 | α=64, β=1 |
| count_penalty | α=64, β=8 | α=64, β=0 | α=32, β=32 | α=64, β=2 | α=32, β=8 | α=32, β=32 | α=16, β=0 | α=16, β=0.5 | α=16, β=4 | α=64, β=4 |
| value_shift | α=16, β=0.5 | α=64, β=0 | α=64, β=0 | α=32, β=2 | α=8, β=1 | α=8, β=0.5 | α=16, β=0 | α=64, β=4 | α=64, β=8 | α=32, β=8 |
| pessimistic_replan | α=64, β=16 | α=64, β=0 | α=32, β=0 | α=8, β=0 | α=32, β=0 | α=32, β=0.5 | α=64, β=1 | α=32, β=1 | α=64, β=4 | α=32, β=1 |
| oracle_entropy | α=16, β=32 | α=16, β=32 | α=32, β=32 | α=16, β=16 | α=32, β=32 | α=16, β=16 | α=32, β=16 | α=64, β=32 | α=64, β=32 | α=32, β=16 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
_No main_plots for this run._
