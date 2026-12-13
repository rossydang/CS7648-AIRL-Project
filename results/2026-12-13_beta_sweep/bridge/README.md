# Bridge vs detour — `2026-12-13_beta_sweep`

A short bridge between two pit rows leads straight to Goal A. In A the bridge is paved (no slip); in B it is icy and slipping sideways drops you into a pit. A long detour along the top or bottom edge is always safe.

**Question:** Does the uncertainty penalty steer the A policy off the icy bridge onto the detour?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world bridge --reuse-airl experiment_results/bridge/2026-12-13_full/airl --output experiment_results/bridge/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:28:33.631880+00:00 (115.7 s)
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
| proposed | 99.6 | 86.6 | 75.5 | 84.8 | 93.5 | 56.5 | 83.2 | 89.7 | 94.9 | 94.6 | 90.5 | 86.3 |
| count_penalty | 99.6 | 86.7 | 76.2 | 67.8 | 93.9 | 56.5 | 54.2 | 94.2 | 94.9 | 94.6 | 86.5 | 82.3 |
| value_shift | 99.8 | 86.6 | 76.2 | 70.0 | 64.8 | 61.3 | 80.5 | 57.9 | 56.3 | 54.8 | 85.8 | 72.2 |
| pessimistic_replan | 94.8 | 77.5 | 66.0 | 66.2 | 63.2 | 58.8 | 33.6 | 55.7 | 54.4 | 52.6 | 12.0 | 57.7 |
| oracle_entropy | 99.7 | 96.8 | 96.9 | 96.4 | 96.5 | 95.6 | 95.0 | 94.7 | 93.8 | 93.0 | 92.5 | 95.5 |
| oracle_replan | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| airl_greedy | 99.6 | 86.5 | 76.0 | 68.0 | 60.5 | 55.6 | 53.5 | 52.1 | 51.1 | 50.7 | 51.2 | 64.1 |

## Selected α, β per δ
| method | δ=0 | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=32, β=0.0 | α=32, β=0.0 | α=64, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=64, β=0.0 | α=32, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=32, β=0.0 | α=32, β=0.0 |
| proposed | α=64, β=2.0 | α=32, β=8.0 | α=16, β=2.0 | α=8, β=16.0 | α=8, β=32.0 | α=32, β=32.0 | α=8, β=16.0 | α=64, β=128.0 | α=16, β=512.0 | α=16, β=512.0 | α=64, β=256.0 |
| count_penalty | α=64, β=2.0 | α=32, β=2.0 | α=32, β=8.0 | α=16, β=0.5 | α=8, β=64.0 | α=32, β=16.0 | α=32, β=4.0 | α=8, β=32.0 | α=16, β=128.0 | α=16, β=128.0 | α=8, β=64.0 |
| value_shift | α=64, β=16.0 | α=64, β=16.0 | α=64, β=16.0 | α=16, β=32.0 | α=16, β=32.0 | α=16, β=32.0 | α=32, β=256.0 | α=16, β=32.0 | α=16, β=32.0 | α=32, β=64.0 | α=64, β=256.0 |
| pessimistic_replan | α=16, β=0.25 | α=16, β=0.0 | α=32, β=16.0 | α=64, β=256.0 | α=64, β=256.0 | α=16, β=512.0 | α=32, β=4.0 | α=32, β=64.0 | α=32, β=512.0 | α=64, β=1024.0 | α=8, β=0.05 |
| oracle_entropy | α=32, β=128.0 | α=16, β=512.0 | α=32, β=1024.0 | α=32, β=1024.0 | α=64, β=2048.0 | α=32, β=1024.0 | α=32, β=1024.0 | α=64, β=2048.0 | α=32, β=512.0 | α=32, β=1024.0 | α=64, β=1024.0 |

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
