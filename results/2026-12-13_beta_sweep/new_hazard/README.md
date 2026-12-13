# New hazard in B — `2026-12-13_beta_sweep`

A row of pits has gaps at both ends. The A route uses the short left gap. In World B a new pit closes the left gap, so the agent must use the far right gap.

**Question:** Can Target demos of a different goal warn the A policy about a hazard it never saw?

## Setup
- Command (paths as recorded at run time): `python run_experiment.py --world new_hazard --reuse-airl experiment_results/new_hazard/2026-12-13_full/airl --output experiment_results/new_hazard/2026-12-13_beta_sweep --betas 0 0.01 0.025 0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 256 512 1024 2048 4096`
- Git commit: `94287de114a421df50087b6c98cc623abe37c7bd`, Python 3.12.12, numpy 2.3.4
- Finished: 2026-12-13T01:28:15.524483+00:00 (97.6 s)
- AIRL: 56 expert episodes, own-world evaluation {'goal_rate': 0.89, 'wumpus_rate': 0.11, 'timeout_rate': 0.0, 'avg_length': 7.135, 'avg_return': 0.7186499999999999}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
- delta_00 / source: 56 episodes
- delta_01 / target: 10 episodes
- delta_02 / target: 11 episodes
- delta_03 / target: 11 episodes
- delta_04 / target: 10 episodes
- delta_05 / target: 20 episodes
- delta_06 / target: 11 episodes
- delta_07 / target: 10 episodes
- delta_08 / target: 10 episodes
- delta_09 / target: 12 episodes
- delta_10 / target: 11 episodes

## Goal-A success in World B (%)
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| airl | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| alpha_only | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| proposed | 72.1 | 48.0 | 41.9 | 68.9 | 52.1 | 40.9 | 70.1 | 41.0 | 66.9 | 42.6 | 54.5 |
| count_penalty | 72.4 | 49.3 | 37.6 | 70.5 | 42.2 | 43.8 | 71.0 | 45.1 | 68.3 | 42.9 | 54.3 |
| value_shift | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| pessimistic_replan | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| oracle_entropy | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| oracle_replan | 93.7 | 92.4 | 91.0 | 90.4 | 88.9 | 88.7 | 88.3 | 87.4 | 86.0 | 85.1 | 89.2 |
| airl_greedy | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Selected α, β per δ
| method | δ=1 | δ=2 | δ=3 | δ=4 | δ=5 | δ=6 | δ=7 | δ=8 | δ=9 | δ=10 |
|---|---|---|---|---|---|---|---|---|---|---|
| airl | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 | α=4.0, β=0.0 |
| alpha_only | α=32, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=16, β=0.0 | α=8, β=0.0 | α=16, β=0.0 | α=8, β=0.0 |
| proposed | α=4, β=64.0 | α=4, β=128.0 | α=2, β=32.0 | α=4, β=256.0 | α=2, β=32.0 | α=4, β=64.0 | α=4, β=128.0 | α=2, β=256.0 | α=8, β=256.0 | α=4, β=64.0 |
| count_penalty | α=4, β=32.0 | α=4, β=32.0 | α=2, β=8.0 | α=4, β=64.0 | α=2, β=8.0 | α=4, β=32.0 | α=4, β=32.0 | α=4, β=128.0 | α=4, β=32.0 | α=2, β=16.0 |
| value_shift | α=8, β=16.0 | α=64, β=256.0 | α=16, β=64.0 | α=32, β=32.0 | α=64, β=256.0 | α=64, β=256.0 | α=32, β=128.0 | α=64, β=256.0 | α=64, β=256.0 | α=64, β=128.0 |
| pessimistic_replan | α=8, β=2.0 | α=16, β=1.0 | α=8, β=2.0 | α=16, β=0.0 | α=16, β=0.0 | α=8, β=0.5 | α=16, β=0.5 | α=16, β=1.0 | α=16, β=0.5 | α=8, β=0.01 |
| oracle_entropy | α=32, β=0.0 | α=16, β=32.0 | α=16, β=64.0 | α=64, β=64.0 | α=16, β=128.0 | α=8, β=1.0 | α=64, β=128.0 | α=64, β=64.0 | α=32, β=64.0 | α=32, β=64.0 |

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
