# Shifted start state — `2026-12-13_full`

Source demos start in the bottom-right corner and walk up the right edge to A. In World B the agent starts in the bottom-left corner, in states the source demonstrations never visited, and must cross a field of scattered pits.

**Question:** Do AIRL values generalise to unvisited states where BC can only act uniformly?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world shifted_start --output experiment_results/shifted_start/2026-12-13_full`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:21:06.512317+00:00 (93.1 s)
- AIRL: 50 expert episodes, own-world evaluation {'goal_rate': 0.845, 'wumpus_rate': 0.155, 'timeout_rate': 0.0, 'avg_length': 7.825, 'avg_return': 0.62175}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 50 episodes
- delta_01 / target: 26 episodes
- delta_02 / target: 12 episodes
- delta_03 / target: 14 episodes
- delta_04 / target: 11 episodes
- delta_05 / target: 14 episodes
- delta_06 / target: 13 episodes
- delta_07 / target: 17 episodes
- delta_08 / target: 23 episodes
- delta_09 / target: 13 episodes
- delta_10 / target: 25 episodes

## Goal-A success in World B (%)
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 29.8 | 28.4 | 29.1 | 27.2 | 25.8 | 25.4 | 23.8 | 23.2 | 22.7 | 21.9 | 25.7 |
| airl | 23.7 | 21.7 | 21.2 | 20.0 | 18.1 | 17.0 | 16.1 | 15.4 | 15.3 | 13.4 | 18.2 |
| alpha_only | 38.1 | 36.1 | 32.6 | 30.2 | 30.1 | 26.2 | 25.3 | 24.6 | 23.0 | 20.0 | 28.6 |
| proposed | 38.1 | 36.1 | 32.6 | 30.2 | 30.1 | 26.2 | 25.3 | 24.6 | 23.0 | 20.5 | 28.7 |
| count_penalty | 38.1 | 36.1 | 32.6 | 30.2 | 30.1 | 25.3 | 25.3 | 24.6 | 23.0 | 19.4 | 28.5 |
| value_shift | 41.2 | 36.1 | 33.7 | 31.5 | 30.1 | 28.1 | 26.2 | 24.6 | 21.3 | 20.4 | 29.3 |
| pessimistic_replan | 4.7 | 8.2 | 8.6 | 5.1 | 6.7 | 7.1 | 6.5 | 7.1 | 4.5 | 5.9 | 6.4 |
| oracle_entropy | 38.6 | 36.1 | 34.6 | 30.6 | 29.4 | 27.5 | 25.0 | 23.9 | 21.9 | 20.7 | 28.8 |
| oracle_replan | 96.7 | 96.1 | 94.7 | 93.9 | 92.8 | 91.6 | 91.2 | 90.2 | 88.5 | 87.5 | 92.3 |
| airl_greedy | 0.0 | 0.1 | 0.1 | 0.1 | 0.4 | 0.4 | 0.5 | 0.7 | 0.8 | 1.0 | 0.4 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 |
| proposed | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0.5 |
| count_penalty | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0.5 | α=8, β=0 | α=8, β=0 | α=8, β=0 | α=8, β=0.5 |
| value_shift | α=8, β=1 | α=8, β=0 | α=8, β=2 | α=8, β=0.5 | α=8, β=0 | α=8, β=2 | α=8, β=1 | α=8, β=0 | α=8, β=0.5 | α=8, β=1 |
| pessimistic_replan | α=8, β=0 | α=4, β=0 | α=4, β=0 | α=8, β=0 | α=4, β=0 | α=4, β=0 | α=4, β=0 | α=4, β=0 | α=8, β=0 | α=4, β=0 |
| oracle_entropy | α=8, β=32 | α=8, β=0 | α=8, β=4 | α=8, β=1 | α=8, β=1 | α=8, β=0.5 | α=8, β=8 | α=8, β=0.5 | α=8, β=0.5 | α=8, β=2 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
_No main_plots for this run._
