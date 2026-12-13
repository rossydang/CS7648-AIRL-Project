# Patchy ice (randomly placed ice) — `2026-12-13_beta_sweep`

World A has uniform low slip. In World B some cells are icy (slip 0.5): Ice covers randomly chosen cells (fixed seed), same number as the near variant.

**Question:** What does the entropy penalty do when ice is unrelated to danger?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world patchy_ice_random --reuse-airl experiment_results/patchy_ice_random/2026-12-13_full/airl --output experiment_results/patchy_ice_random/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:28:56.519414+00:00 (138.6 s)
- AIRL: 52 expert episodes, own-world evaluation {'goal_rate': 0.76, 'wumpus_rate': 0.24, 'timeout_rate': 0.0, 'avg_length': 13.58, 'avg_return': 0.39419999999999994}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 52 episodes
- delta_01 / target: 9 episodes
- delta_02 / target: 15 episodes
- delta_03 / target: 30 episodes
- delta_04 / target: 11 episodes
- delta_05 / target: 16 episodes
- delta_06 / target: 10 episodes
- delta_07 / target: 10 episodes
- delta_08 / target: 10 episodes
- delta_09 / target: 10 episodes
- delta_10 / target: 10 episodes

## Goal-A success in World B (%)
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 85.5 | 83.0 | 79.9 | 77.4 | 74.2 | 70.3 | 68.0 | 64.5 | 60.4 | 57.0 | 72.0 |
| airl | 68.8 | 65.3 | 62.3 | 60.0 | 55.7 | 53.2 | 50.8 | 47.9 | 43.9 | 42.5 | 55.0 |
| alpha_only | 89.4 | 86.6 | 83.7 | 80.4 | 77.7 | 74.1 | 72.1 | 68.9 | 68.0 | 61.6 | 76.2 |
| proposed | 89.4 | 86.5 | 83.7 | 82.8 | 77.6 | 74.1 | 74.5 | 70.2 | 68.0 | 64.6 | 77.1 |
| count_penalty | 89.6 | 85.5 | 83.7 | 80.4 | 77.1 | 74.1 | 72.4 | 68.8 | 68.0 | 64.6 | 76.4 |
| value_shift | 87.9 | 86.1 | 83.7 | 80.8 | 77.0 | 74.0 | 71.7 | 70.4 | 68.0 | 64.9 | 76.4 |
| pessimistic_replan | 84.0 | 89.8 | 85.0 | 71.5 | 69.3 | 72.4 | 62.1 | 66.4 | 57.2 | 69.5 | 72.7 |
| oracle_entropy | 87.2 | 86.6 | 82.8 | 80.8 | 77.8 | 74.1 | 72.5 | 70.0 | 68.0 | 64.5 | 76.4 |
| oracle_replan | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 |
| airl_greedy | 90.0 | 87.2 | 84.0 | 81.4 | 78.3 | 76.3 | 73.2 | 70.9 | 67.7 | 65.3 | 77.4 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=0.0 | α=32, β=0.0 |
| proposed | α=64, β=0.0 | α=64, β=16.0 | α=64, β=0.0 | α=64, β=128.0 | α=64, β=16.0 | α=64, β=0.0 | α=64, β=64.0 | α=64, β=0.25 | α=64, β=0.0 | α=64, β=1.0 |
| count_penalty | α=64, β=16.0 | α=64, β=0.5 | α=64, β=0.0 | α=64, β=0.0 | α=64, β=8.0 | α=64, β=0.0 | α=64, β=0.5 | α=64, β=0.25 | α=64, β=0.0 | α=64, β=0.5 |
| value_shift | α=32, β=0.5 | α=64, β=4.0 | α=64, β=0.0 | α=64, β=0.5 | α=64, β=2.0 | α=64, β=2.0 | α=64, β=2.0 | α=64, β=0.5 | α=64, β=0.0 | α=64, β=1.0 |
| pessimistic_replan | α=64, β=0.5 | α=64, β=4.0 | α=64, β=0.25 | α=64, β=0.0 | α=64, β=0.1 | α=64, β=32.0 | α=64, β=4.0 | α=64, β=2.0 | α=64, β=0.5 | α=64, β=0.05 |
| oracle_entropy | α=16, β=4.0 | α=64, β=0.0 | α=64, β=1.0 | α=64, β=0.5 | α=64, β=16.0 | α=64, β=0.0 | α=64, β=2.0 | α=64, β=4.0 | α=64, β=0.0 | α=64, β=32.0 |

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
