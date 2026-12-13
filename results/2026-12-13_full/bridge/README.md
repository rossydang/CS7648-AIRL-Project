# Bridge vs detour — `2026-12-13_full`

A short bridge between two pit rows leads straight to Goal A. In A the bridge is paved (no slip); in B it is icy and slipping sideways drops you into a pit. A long detour along the top or bottom edge is always safe.

**Question:** Does the uncertainty penalty steer the A policy off the icy bridge onto the detour?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world bridge --output experiment_results/bridge/2026-12-13_full`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:20:36.794859+00:00 (63.3 s)
- AIRL: 50 expert episodes, own-world evaluation {'goal_rate': 0.915, 'wumpus_rate': 0.085, 'timeout_rate': 0.0, 'avg_length': 8.715, 'avg_return': 0.75285}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 50 episodes
- delta_00 / target: 35 episodes
- delta_01 / target: 22 episodes
- delta_02 / target: 20 episodes
- delta_03 / target: 20 episodes
- delta_04 / target: 20 episodes
- delta_05 / target: 10 episodes
- delta_06 / target: 23 episodes
- delta_07 / target: 22 episodes
- delta_08 / target: 9 episodes
- delta_09 / target: 10 episodes
- delta_10 / target: 13 episodes

## Goal-A success in World B (%)
| method | δ=0 | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 95.2 | 83.9 | 75.0 | 67.2 | 60.9 | 55.3 | 52.2 | 50.0 | 48.9 | 47.7 | 48.3 | 62.2 |
| airl | 90.3 | 77.4 | 66.7 | 58.6 | 51.7 | 45.9 | 42.0 | 39.1 | 36.5 | 36.5 | 34.9 | 52.7 |
| alpha_only | 99.5 | 86.6 | 76.2 | 67.6 | 60.8 | 55.8 | 53.3 | 50.4 | 51.1 | 50.7 | 51.6 | 64.0 |
| proposed | 99.6 | 86.6 | 75.5 | 84.8 | 93.5 | 56.5 | 83.2 | 91.6 | 89.1 | 87.8 | 76.1 | 84.0 |
| count_penalty | 99.6 | 86.7 | 76.2 | 67.8 | 94.2 | 56.5 | 54.2 | 94.2 | 91.0 | 92.3 | 80.3 | 81.2 |
| value_shift | 99.8 | 86.6 | 76.2 | 70.0 | 64.8 | 61.3 | 59.2 | 57.9 | 56.3 | 56.5 | 52.3 | 67.4 |
| pessimistic_replan | 94.8 | 77.5 | 66.0 | 54.9 | 46.6 | 39.6 | 33.6 | 49.6 | 33.9 | 26.6 | 11.9 | 48.6 |
| oracle_entropy | 99.6 | 86.6 | 80.7 | 85.9 | 84.3 | 84.9 | 83.8 | 82.7 | 81.5 | 80.6 | 78.7 | 84.5 |
| oracle_replan | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| airl_greedy | 99.6 | 86.5 | 76.0 | 68.0 | 60.5 | 55.6 | 53.5 | 52.1 | 51.1 | 50.7 | 51.2 | 64.1 |

## Selected α, β per δ
| method | δ=0 | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=32, β=0.0 | α=32, β=0.0 | α=64, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=64, β=0.0 | α=32, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=32, β=0.0 | α=32, β=0.0 |
| proposed | α=64, β=2 | α=32, β=8 | α=16, β=2 | α=8, β=16 | α=8, β=32 | α=32, β=32 | α=8, β=16 | α=8, β=32 | α=8, β=32 | α=8, β=32 | α=8, β=32 |
| count_penalty | α=64, β=2 | α=32, β=2 | α=32, β=8 | α=16, β=0.5 | α=8, β=32 | α=32, β=16 | α=32, β=4 | α=8, β=32 | α=16, β=32 | α=8, β=32 | α=4, β=32 |
| value_shift | α=64, β=16 | α=64, β=16 | α=64, β=16 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=64, β=16 |
| pessimistic_replan | α=16, β=0.5 | α=16, β=0 | α=32, β=16 | α=32, β=4 | α=64, β=0 | α=64, β=8 | α=32, β=4 | α=16, β=32 | α=8, β=32 | α=64, β=32 | α=16, β=0 |
| oracle_entropy | α=64, β=32 | α=32, β=0 | α=8, β=32 | α=8, β=32 | α=8, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 | α=16, β=32 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
_No main_plots for this run._
