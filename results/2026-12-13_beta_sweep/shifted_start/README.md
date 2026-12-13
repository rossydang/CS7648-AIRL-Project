# Shifted start state — `2026-12-13_beta_sweep`

Source demos start in the bottom-right corner and walk up the right edge to A. In World B the agent starts in the bottom-left corner, in states the source demonstrations never visited, and must cross a field of scattered pits.

**Question:** Do AIRL values generalise to unvisited states where BC can only act uniformly?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world shifted_start --reuse-airl experiment_results/shifted_start/2026-12-13_full/airl --output experiment_results/shifted_start/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:29:08.428931+00:00 (150.4 s)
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
| proposed | 38.4 | 35.9 | 34.0 | 31.2 | 30.1 | 27.0 | 25.3 | 24.6 | 21.9 | 20.2 | 28.9 |
| count_penalty | 38.1 | 36.1 | 34.0 | 30.9 | 30.0 | 27.9 | 25.0 | 24.6 | 21.6 | 20.4 | 28.9 |
| value_shift | 41.2 | 35.8 | 33.6 | 31.5 | 30.1 | 28.1 | 26.2 | 23.1 | 21.3 | 20.7 | 29.2 |
| pessimistic_replan | 8.4 | 8.3 | 7.6 | 7.2 | 6.7 | 7.4 | 6.5 | 3.5 | 3.7 | 6.0 | 6.5 |
| oracle_entropy | 36.7 | 35.6 | 34.9 | 30.9 | 29.4 | 26.6 | 25.0 | 23.9 | 21.9 | 20.7 | 28.6 |
| oracle_replan | 96.7 | 96.1 | 94.7 | 93.9 | 92.8 | 91.6 | 91.2 | 90.2 | 88.5 | 87.5 | 92.3 |
| airl_greedy | 0.0 | 0.1 | 0.1 | 0.1 | 0.4 | 0.4 | 0.5 | 0.7 | 0.8 | 1.0 | 0.4 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.0 |
| proposed | α=8, β=0.025 | α=8, β=0.01 | α=8, β=0.01 | α=8, β=0.025 | α=8, β=0.0 | α=8, β=0.1 | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.025 | α=8, β=0.025 |
| count_penalty | α=8, β=0.0 | α=8, β=0.0 | α=8, β=0.05 | α=8, β=0.025 | α=8, β=0.05 | α=8, β=0.1 | α=8, β=0.25 | α=8, β=0.0 | α=8, β=0.1 | α=8, β=0.05 |
| value_shift | α=8, β=1.0 | α=8, β=0.05 | α=8, β=0.05 | α=8, β=0.5 | α=8, β=0.0 | α=8, β=2.0 | α=8, β=1.0 | α=8, β=0.1 | α=8, β=0.5 | α=8, β=0.1 |
| pessimistic_replan | α=4, β=0.1 | α=4, β=0.025 | α=4, β=0.01 | α=4, β=0.025 | α=4, β=0.0 | α=4, β=0.01 | α=4, β=0.0 | α=8, β=0.1 | α=8, β=0.05 | α=4, β=0.05 |
| oracle_entropy | α=8, β=0.1 | α=8, β=0.05 | α=8, β=0.25 | α=8, β=0.1 | α=8, β=1.0 | α=8, β=0.05 | α=8, β=8.0 | α=8, β=0.5 | α=8, β=0.05 | α=8, β=2.0 |

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
![1_overview](main_plots/1_overview.png)
![2_success_vs_delta](main_plots/2_success_vs_delta.png)
![3_policy_maps_d01](main_plots/3_policy_maps_d01.png)
![3_policy_maps_d10](main_plots/3_policy_maps_d10.png)
![4_rollouts_d01](main_plots/4_rollouts_d01.png)
![4_rollouts_d10](main_plots/4_rollouts_d10.png)
![5_uncertainty_d01](main_plots/5_uncertainty_d01.png)
![5_uncertainty_d10](main_plots/5_uncertainty_d10.png)
