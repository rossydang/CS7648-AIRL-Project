# Patchy ice (ice next to pits) — `2026-12-13_beta_sweep`

World A has uniform low slip. In World B some cells are icy (slip 0.5): Ice covers the cells next to pits, so high entropy really is dangerous.

**Question:** Does the entropy penalty help when uncertainty and danger coincide?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world patchy_ice_near --reuse-airl experiment_results/patchy_ice_near/2026-12-13_full/airl --output experiment_results/patchy_ice_near/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:29:13.933181+00:00 (155.9 s)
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
| proposed | 86.3 | 80.0 | 73.7 | 69.0 | 67.6 | 58.2 | 52.8 | 50.6 | 45.5 | 42.7 | 62.7 |
| count_penalty | 85.3 | 80.0 | 79.8 | 68.1 | 64.7 | 65.9 | 54.5 | 50.9 | 45.8 | 41.7 | 63.7 |
| value_shift | 85.2 | 80.0 | 73.6 | 67.4 | 62.5 | 57.9 | 52.8 | 49.9 | 46.8 | 41.1 | 61.7 |
| pessimistic_replan | 83.9 | 77.0 | 78.9 | 46.3 | 64.4 | 60.1 | 54.9 | 52.3 | 45.6 | 41.5 | 60.5 |
| oracle_entropy | 89.4 | 84.9 | 80.0 | 75.4 | 70.7 | 67.7 | 61.9 | 58.3 | 54.7 | 49.3 | 69.2 |
| oracle_replan | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 99.7 | 99.9 |
| airl_greedy | 85.9 | 80.5 | 73.6 | 68.5 | 64.1 | 59.2 | 54.1 | 50.2 | 46.3 | 42.6 | 62.5 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=16, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=16, β=0.0 | α=8, β=0.0 | α=16, β=0.0 | α=32, β=0.0 | α=32, β=0.0 | α=32, β=0.0 |
| proposed | α=32, β=16.0 | α=64, β=0.0 | α=32, β=2.0 | α=32, β=0.25 | α=32, β=64.0 | α=64, β=8.0 | α=16, β=0.0 | α=32, β=32.0 | α=16, β=1.0 | α=64, β=1.0 |
| count_penalty | α=64, β=8.0 | α=64, β=0.0 | α=64, β=64.0 | α=32, β=0.05 | α=32, β=8.0 | α=64, β=64.0 | α=16, β=0.25 | α=16, β=0.5 | α=16, β=4.0 | α=64, β=4.0 |
| value_shift | α=16, β=0.25 | α=64, β=0.0 | α=64, β=0.0 | α=32, β=0.25 | α=8, β=1.0 | α=8, β=0.5 | α=16, β=0.0 | α=32, β=0.25 | α=64, β=8.0 | α=32, β=8.0 |
| pessimistic_replan | α=64, β=16.0 | α=64, β=0.0 | α=32, β=0.0 | α=8, β=0.05 | α=32, β=0.01 | α=32, β=0.5 | α=64, β=1.0 | α=32, β=1.0 | α=64, β=4.0 | α=32, β=1.0 |
| oracle_entropy | α=64, β=128.0 | α=64, β=128.0 | α=64, β=64.0 | α=64, β=64.0 | α=64, β=64.0 | α=16, β=16.0 | α=32, β=16.0 | α=64, β=32.0 | α=64, β=32.0 | α=32, β=16.0 |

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
