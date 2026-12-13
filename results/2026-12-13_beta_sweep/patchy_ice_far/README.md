# Patchy ice (ice far from pits) — `2026-12-13_beta_sweep`

World A has uniform low slip. In World B some cells are icy (slip 0.5): Ice covers the cells furthest from any pit; slipping there costs time but is harmless, while the ice-free cells hug the pits.

**Question:** Does the entropy penalty hurt when uncertainty and danger are anti-correlated?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world patchy_ice_far --reuse-airl experiment_results/patchy_ice_far/2026-12-13_full/airl --output experiment_results/patchy_ice_far/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:28:51.524810+00:00 (133.6 s)
- AIRL: 52 expert episodes, own-world evaluation {'goal_rate': 0.76, 'wumpus_rate': 0.24, 'timeout_rate': 0.0, 'avg_length': 13.58, 'avg_return': 0.39419999999999994}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 52 episodes
- delta_01 / target: 10 episodes
- delta_02 / target: 11 episodes
- delta_03 / target: 4 episodes
- delta_04 / target: 12 episodes
- delta_05 / target: 7 episodes
- delta_06 / target: 15 episodes
- delta_07 / target: 10 episodes
- delta_08 / target: 10 episodes
- delta_09 / target: 12 episodes
- delta_10 / target: 8 episodes

## Goal-A success in World B (%)
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 88.0 | 86.6 | 85.7 | 84.2 | 83.2 | 82.5 | 80.4 | 79.4 | 78.2 | 76.3 | 82.5 |
| airl | 70.0 | 69.1 | 67.3 | 65.5 | 64.8 | 60.8 | 59.9 | 58.9 | 56.4 | 55.8 | 62.8 |
| alpha_only | 90.1 | 90.3 | 89.2 | 88.4 | 87.1 | 85.6 | 84.3 | 83.5 | 81.3 | 79.7 | 86.0 |
| proposed | 90.8 | 90.3 | 88.7 | 89.4 | 88.8 | 87.8 | 84.5 | 87.1 | 85.0 | 79.4 | 87.2 |
| count_penalty | 91.2 | 90.3 | 89.2 | 89.3 | 89.8 | 88.5 | 85.6 | 85.5 | 85.0 | 81.1 | 87.6 |
| value_shift | 90.8 | 90.3 | 89.2 | 88.4 | 86.6 | 85.6 | 84.1 | 83.0 | 81.7 | 79.4 | 85.9 |
| pessimistic_replan | 93.1 | 86.7 | 92.0 | 82.9 | 85.8 | 91.3 | 74.4 | 44.0 | 72.1 | 68.4 | 79.1 |
| oracle_entropy | 90.5 | 89.9 | 89.2 | 88.4 | 87.1 | 85.6 | 84.5 | 83.5 | 81.3 | 79.7 | 86.0 |
| oracle_replan | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.2 | 99.9 |
| airl_greedy | 91.1 | 90.1 | 89.4 | 88.6 | 88.0 | 86.3 | 85.5 | 83.5 | 83.2 | 80.5 | 86.6 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=32, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 |
| proposed | α=32, β=16.0 | α=64, β=0.0 | α=64, β=8.0 | α=32, β=16.0 | α=64, β=16.0 | α=32, β=32.0 | α=64, β=32.0 | α=64, β=64.0 | α=64, β=32.0 | α=64, β=0.1 |
| count_penalty | α=64, β=16.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=16.0 | α=64, β=16.0 | α=64, β=16.0 | α=64, β=16.0 | α=64, β=16.0 | α=32, β=8.0 | α=64, β=16.0 |
| value_shift | α=64, β=2.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=2.0 | α=64, β=0.0 | α=64, β=1.0 | α=64, β=1.0 | α=64, β=2.0 | α=64, β=0.25 |
| pessimistic_replan | α=64, β=0.05 | α=32, β=0.01 | α=64, β=0.05 | α=64, β=0.05 | α=64, β=8.0 | α=64, β=16.0 | α=64, β=0.25 | α=8, β=0.025 | α=64, β=16.0 | α=64, β=4.0 |
| oracle_entropy | α=64, β=64.0 | α=64, β=32.0 | α=64, β=16.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=8.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 |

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
