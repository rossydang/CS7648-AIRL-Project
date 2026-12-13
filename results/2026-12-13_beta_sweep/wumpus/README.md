# wumpus — `2026-12-13_beta_sweep`



**Question:** 

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world wumpus --reuse-airl experiment_results/wumpus/2026-12-13_full/airl --output experiment_results/wumpus/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:27:32.545785+00:00 (54.6 s)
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
| proposed | 97.2 | 95.3 | 94.4 | 91.6 | 91.5 | 89.8 | 93.3 |
| count_penalty | 97.2 | 94.5 | 93.7 | 92.2 | 91.5 | 90.8 | 93.3 |
| value_shift | 95.0 | 90.6 | 89.8 | 91.6 | 90.6 | 87.5 | 90.9 |
| pessimistic_replan | 94.0 | 93.9 | 94.9 | 94.0 | 90.3 | 89.4 | 92.8 |
| oracle_entropy | 95.9 | 95.4 | 93.3 | 88.6 | 87.9 | 88.4 | 91.6 |
| oracle_replan | 99.3 | 98.4 | 97.0 | 96.2 | 94.6 | 93.8 | 96.5 |
| airl_greedy | 90.8 | 88.8 | 88.2 | 87.9 | 88.7 | 88.3 | 88.8 |

## Selected α, β per δ
| method | δ=0 | δ=1 | δ=2 | δ=5 | δ=8 | δ=10 |
|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=8, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=32, β=0.0 |
| proposed | α=64, β=1024.0 | α=64, β=128.0 | α=64, β=128.0 | α=64, β=32.0 | α=32, β=64.0 | α=64, β=64.0 |
| count_penalty | α=64, β=128.0 | α=32, β=16.0 | α=64, β=32.0 | α=64, β=32.0 | α=32, β=8.0 | α=32, β=16.0 |
| value_shift | α=64, β=128.0 | α=16, β=1.0 | α=16, β=0.25 | α=32, β=32.0 | α=32, β=32.0 | α=16, β=0.1 |
| pessimistic_replan | α=64, β=64.0 | α=64, β=0.25 | α=64, β=0.0 | α=64, β=16.0 | α=32, β=16.0 | α=64, β=0.0 |
| oracle_entropy | α=16, β=16.0 | α=64, β=128.0 | α=64, β=64.0 | α=16, β=0.0 | α=32, β=2.0 | α=32, β=2.0 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
![1_overview](main_plots/1_overview.png)
![2_success_vs_delta](main_plots/2_success_vs_delta.png)
![3_policy_maps_d00](main_plots/3_policy_maps_d00.png)
![3_policy_maps_d10](main_plots/3_policy_maps_d10.png)
![4_rollouts_d00](main_plots/4_rollouts_d00.png)
![4_rollouts_d10](main_plots/4_rollouts_d10.png)
![5_uncertainty_d00](main_plots/5_uncertainty_d00.png)
![5_uncertainty_d10](main_plots/5_uncertainty_d10.png)
