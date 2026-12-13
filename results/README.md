# Results (tracked)

This folder holds small, curated summaries that are committed to git. The full outputs of every run (episodes, per-delta arrays, AIRL models, all figures, copied input data) stay in the gitignored `local_results/` folder.

| folder | content |
|---|---|
| [2026-12-13_beta_sweep/](2026-12-13_beta_sweep/README.md) | **Main results.** All 7 worlds, wide beta grid (0 to 4096), with main plots for each world and combined plots across worlds |
| [2026-12-13_full/](2026-12-13_full/README.md) | First full run on the human data with the default grids, plus the cross-world summary |
| [2026-12-13_wide_beta/](2026-12-13_wide_beta/README.md) | Intermediate wider beta grid (wumpus, bridge, new_hazard) |
| [2026-12-07_entropy_transfer/](2026-12-07_entropy_transfer/README.md) | Frozen, self-contained early experiment (has its own code copy and `reproduce.sh`) |
| [legacy/](legacy/) | Older MLE, rollout and transfer outputs from the flat-layout scripts |

Each `<run>/<world>/` folder has a `README.md` (setup, demo counts, success table, chosen alpha/beta, plots), `config.json`, `comparison.csv`, `demo_manifest.csv` (demo files with sha256) and `main_plots/`. The `command` recorded in old configs uses the paths from before the restructure (`run_experiment.py`, `experiment_results/`). Today the same runs are `python scripts/run_experiment.py ...` with outputs in `local_results/experiments/`.

Add a run:

```bash
python scripts/run_experiment.py --world bridge --output local_results/experiments/bridge/my_run
python scripts/paper_plots.py local_results/experiments/bridge/my_run
python scripts/publish_results.py my_run
```
