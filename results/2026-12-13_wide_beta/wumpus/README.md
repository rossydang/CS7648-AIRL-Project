# wumpus — `2026-12-13_wide_beta`



**Question:** 

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world wumpus --reuse-airl experiment_results/wumpus/2026-12-13_full/airl --output experiment_results/wumpus/2026-12-13_wide_beta --methods bc airl alpha_only proposed value_shift count_penalty oracle_replan --betas 0 0.5 1 2 4 8 16 32 64 128 256 512 --no-plots`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:23:20.687306+00:00 (12.3 s)
- AIRL: 55 expert episodes, own-world evaluation {'goal_rate': 0.9, 'wumpus_rate': 0.1, 'timeout_rate': 0.0, 'avg_length': 11.06, 'avg_return': 0.6994}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 15 episodes
- delta_00 / target: 11 episodes
- delta_01 / source: 9 episodes
- delta_01 / target: 23 episodes
- delta_02 / source: 9 episodes
- delta_02 / target: 12 episodes
- delta_03 / source: 4 episodes
- delta_05 / target: 28 episodes
- delta_08 / source: 8 episodes
- delta_08 / target: 11 episodes
- delta_10 / source: 10 episodes
- delta_10 / target: 26 episodes

## Goal-A success in World B (%)
| method | δ=0 | δ=1 | δ=2 | δ=5 | δ=8 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| bc | 89.9 | 87.1 | 86.0 | 82.9 | 80.8 | 78.9 | 84.3 |
| airl | 88.5 | 85.2 | 83.3 | 79.9 | 76.7 | 74.5 | 81.4 |
| alpha_only | 92.8 | 90.8 | 89.1 | 88.6 | 89.1 | 88.2 | 89.8 |
| proposed | 96.1 | 95.3 | 94.4 | 91.6 | 91.5 | 89.8 | 93.1 |
| count_penalty | 97.2 | 94.5 | 93.7 | 92.2 | 91.5 | 90.8 | 93.3 |
| value_shift | 95.0 | 90.6 | 89.9 | 91.6 | 90.6 | 88.6 | 91.0 |
| oracle_replan | 99.3 | 98.4 | 97.0 | 96.2 | 94.6 | 93.8 | 96.5 |

## Selected α, β per δ
| method | δ=0 | δ=1 | δ=2 | δ=5 | δ=8 | δ=10 |
|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=8, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=32, β=0.0 |
| proposed | α=32, β=64.0 | α=64, β=128.0 | α=64, β=128.0 | α=64, β=32.0 | α=32, β=64.0 | α=64, β=64.0 |
| count_penalty | α=64, β=128.0 | α=32, β=16.0 | α=64, β=32.0 | α=64, β=32.0 | α=32, β=8.0 | α=32, β=16.0 |
| value_shift | α=64, β=128.0 | α=16, β=1.0 | α=8, β=1.0 | α=32, β=32.0 | α=32, β=32.0 | α=32, β=64.0 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
_No main_plots for this run._
