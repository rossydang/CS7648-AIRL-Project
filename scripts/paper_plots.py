"""Paper figures from finished run_experiment.py runs (no retraining, no new rollouts).

Per run, writes <run>/main_plots/:
  1_overview.png              World A and World B (highest delta): slip shading, hazards, demo routes
  2_success_vs_delta.png      Goal A success in World B vs delta for the key methods (95% CI)
  3_policy_maps_dXX.png       AIRL vs proposed vs count_penalty vs oracle policies, shaded by target-demo visits
  4_rollouts_dXX.png          copy of figures/rollouts_dXX.png
  5_uncertainty_dXX.png       copy of figures/uncertainty_dXX.png
for the lowest and highest delta level of the run (override with --levels).

With several runs, also writes cross-world panels into --combined-dir:
  1_overview_all_worlds.png, 2_success_vs_delta_all_worlds.png

Example:
  python scripts/paper_plots.py local_results/experiments/*/2026-12-13_beta_sweep --combined-dir local_results/main_plots_2026-12-13_beta_sweep
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from airl_transfer.collect import load_trajectories  # noqa: E402
from airl_transfer.environment import GridWorld  # noqa: E402
from airl_transfer.experiment_plots import METHOD_STYLE, cell_slip, draw_arrows, grid_axes, mark_cells, visitation  # noqa: E402

KEY_METHODS = ('bc', 'airl', 'alpha_only', 'proposed', 'count_penalty', 'value_shift', 'oracle_replan')
POLICY_METHODS = ('airl', 'proposed', 'count_penalty', 'oracle_replan')
LABELS = {'bc': 'BC', 'airl': 'AIRL', 'alpha_only': 'alpha only', 'proposed': 'proposed (entropy)',
          'count_penalty': 'count penalty', 'value_shift': 'value shift', 'oracle_replan': 'oracle (true B)'}


class Run:
    def __init__(self, path):
        self.path = Path(path)
        self.args = json.loads((self.path / 'config.json').read_text())['args']
        self.world_name = self.args['world']
        self.size = self.args['grid_size']
        self.seed = self.args['dynamics_seed']
        with open(self.path / 'comparison.csv') as f:
            self.rows = list(csv.DictReader(f))
        self.levels = sorted({int(r['delta_level']) for r in self.rows})
        self.data = self.path / 'inputs' / 'data'

    def world(self, level, task):
        return GridWorld(self.size, level, task, dynamics_seed=self.seed, scenario=self.world_name)

    def episodes(self, task, level=None):
        return load_trajectories(self.data, self.size, task, level, dynamics_seed=self.seed, world=self.world_name)

    def npz(self, level, name):
        return np.load(self.path / 'deltas' / f'delta_{level:02d}' / f'{name}.npz', allow_pickle=True)

    def row(self, level, method):
        return next(r for r in self.rows if int(r['delta_level']) == level and r['method'] == method)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {path}')


def route_overlay(ax, w, episodes):
    """Demo visitation as orange dots whose size scales with visits per episode."""
    v = visitation(episodes, w.size) / max(1, len(episodes))
    for s, val in enumerate(v):
        if val > 0:
            r, c = w.to_cell(s)
            ax.scatter(c, r, s=40 + 260 * min(val, 1.5) / 1.5, color='tab:orange', alpha=0.55, edgecolors='none')


# ------------------------------------------------------------------------------- 1
def overview_panels(axes, run, vmax=None):
    hi = run.levels[-1]
    a, b = run.world(0, 'source'), run.world(hi, 'target')
    src, tgt = run.episodes('source'), run.episodes('target')
    vmax = vmax or max(cell_slip(a).max(), cell_slip(b).max(), 1e-6)
    panels = ((a, src, f'{run.world_name}: World A\nsource demos to Goal A ({len(src)})'),
              (b, tgt, f'{run.world_name}: World B (delta={hi / 10:.1f} dynamics)\n'
                       f'target demos to Goal B, all deltas ({len(tgt)})'))
    im = None
    for ax, (w, eps, title) in zip(axes, panels):
        im = ax.imshow(cell_slip(w), cmap='Blues', vmin=0, vmax=vmax)
        route_overlay(ax, w, eps)
        mark_cells(ax, w)
        grid_axes(ax, w.size, title)
    return im


def plot_overview(run, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9))
    im = overview_panels(axes, run)
    fig.colorbar(im, ax=axes, shrink=0.75, label='mean slip probability')
    fig.suptitle('S start, A/B goals, X pit, orange = demo visits per episode', fontsize=9)
    save(fig, out / '1_overview.png')


# ------------------------------------------------------------------------------- 2
def success_panel(ax, run, legend=False):
    for m in KEY_METHODS:
        rows = sorted((r for r in run.rows if r['method'] == m), key=lambda r: float(r['delta']))
        if not rows:
            continue
        x = [float(r['delta']) for r in rows]
        y = [100 * float(r['goal_a_success_rate']) for r in rows]
        e = [100 * float(r['success_ci95']) for r in rows]
        color, ls = METHOD_STYLE[m]
        ax.errorbar(x, y, yerr=e, label=LABELS[m], color=color, linestyle=ls, marker='o', ms=3, capsize=2,
                    linewidth=2.2 if m == 'proposed' else 1.3)
    ax.set_ylim(-3, 103)
    ax.set_xlabel('delta (World B shift)')
    ax.set_ylabel('Goal A success in World B (%)')
    ax.set_title(run.world_name, fontsize=10)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=7, loc='lower left')


def plot_success(run, out):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    success_panel(ax, run, legend=True)
    save(fig, out / '2_success_vs_delta.png')


# ------------------------------------------------------------------------------- 3
def plot_policy_maps(run, level, out):
    w = run.world(level, 'target')
    n = w.size
    pol, est = run.npz(level, 'policies'), run.npz(level, 'estimates')
    demo_visits = est['counts'].sum(axis=1).reshape(n, n)
    terminal = np.zeros(n * n, dtype=bool)
    terminal[list(w.hazard_ids) + [w.to_id(w.goal_a)]] = True
    fig, axes = plt.subplots(1, len(POLICY_METHODS), figsize=(3.7 * len(POLICY_METHODS), 4.1))
    for ax, m in zip(axes, POLICY_METHODS):
        r = run.row(level, m)
        im = ax.imshow(demo_visits, cmap='Greens', vmin=0, vmax=max(1, demo_visits.max()))
        draw_arrows(ax, pol[m], w, terminal)
        mark_cells(ax, w)
        params = f"\nalpha={float(r['alpha']):g}, beta={float(r['beta']):g}" if r['beta'] not in ('', 'None') else '\n'
        grid_axes(ax, n, f"{LABELS[m]}{params}\nsuccess {100 * float(r['goal_a_success_rate']):.1f}%, "
                         f"hazard {100 * float(r['hazard_rate']):.1f}%")
    fig.colorbar(im, ax=axes, shrink=0.7, label='target-demo actions taken from state')
    fig.suptitle(f'{run.world_name}, World B delta={level / 10:.1f}: policies for Goal A '
                 f'(arrow length = action probability)', fontsize=10)
    save(fig, out / f'3_policy_maps_d{level:02d}.png')


# ------------------------------------------------------------------------------- run / combined
def plot_run(run, levels):
    out = run.path / 'main_plots'
    out.mkdir(exist_ok=True)
    print(f'{run.path}:')
    plot_overview(run, out)
    plot_success(run, out)
    for level in levels:
        plot_policy_maps(run, level, out)
        for i, name in ((4, 'rollouts'), (5, 'uncertainty')):
            src = run.path / 'figures' / f'{name}_d{level:02d}.png'
            if src.exists():
                shutil.copy2(src, out / f'{i}_{name}_d{level:02d}.png')
                print(f'  copied {src.name}')
            else:
                print(f'  missing {src} (run was made with --no-plots?)')


def plot_combined(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(runs), 2, figsize=(7.6, 3.7 * len(runs)), squeeze=False)
    vmax = max(max(cell_slip(r.world(0, 'source')).max(), cell_slip(r.world(r.levels[-1], 'target')).max())
               for r in runs)
    for row, run in zip(axes, runs):
        im = overview_panels(row, run, vmax)
    fig.colorbar(im, ax=axes, shrink=0.3, label='mean slip probability')
    save(fig, out / '1_overview_all_worlds.png')

    cols = min(4, len(runs))
    nrows = -(-len(runs) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4.3 * cols, 3.6 * nrows), squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis('off')
    for ax, run in zip(axes.flat, runs):
        success_panel(ax, run)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right', fontsize=9, bbox_to_anchor=(0.98, 0.08))
    fig.suptitle('Goal A success in World B (test rollouts, 95% CI)', fontsize=11)
    fig.tight_layout()
    save(fig, out / '2_success_vs_delta_all_worlds.png')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', type=Path, help='run_experiment.py output folders')
    ap.add_argument('--levels', type=int, nargs='*', default=None,
                    help='Delta levels for per-level plots (default: lowest and highest of each run)')
    ap.add_argument('--combined-dir', type=Path, default=None, help='Where to write cross-world figures')
    args = ap.parse_args(argv)
    runs = [Run(p) for p in args.runs]
    for run in runs:
        levels = args.levels or sorted({run.levels[0], run.levels[-1]})
        plot_run(run, [lv for lv in levels if lv in run.levels])
    if args.combined_dir and len(runs) > 1:
        plot_combined(runs, args.combined_dir)


if __name__ == '__main__':
    main()
