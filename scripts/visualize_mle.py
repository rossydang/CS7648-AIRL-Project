"""Estimate and visualize Target World dynamics from recorded demonstrations.

Examples:
    python scripts/visualize_mle.py --grid-size 5 --delta-level 5
    python scripts/visualize_mle.py --grid-size 5 --delta-level 5 --show
    python scripts/visualize_mle.py --grid-size 5 --delta-level 5 --state 12 --action UP
    python scripts/visualize_mle.py --grid-size 5 --delta-level 5 --compare-true
    python scripts/visualize_mle.py --world bridge --delta-level 10 --compare-true

The MLE is always computed from observed trajectories, never from the true
simulator dynamics. --compare-true is a separate diagnostic (simulation only).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

from airl_transfer.collect import DATA_ROOT, load_trajectories, transition_counts
from airl_transfer.paths import LOCAL_RESULTS_ROOT
from airl_transfer.environment import ACTIONS, DEFAULT_DYNAMICS_SEED, GRID_SIZES, GridWorld
from airl_transfer.worlds import CLASSIC, WORLD_NAMES, default_grid_size

DIRECTION_ARROWS = ('↑', '→', '↓', '←')


def estimate(episodes, world):
    """Return (counts, mle, visits, valid_action_mask, observed_mask)."""
    n_states = world.size ** 2
    counts = transition_counts(episodes, n_states)
    valid = world.action_mask()
    visits = counts.sum(axis=2)
    invalid_visits = int(visits[~valid].sum())
    if invalid_visits:
        raise ValueError(f'{invalid_visits} invalid (wall-directed) actions found in demonstrations')
    mle = np.divide(counts, visits[..., None], out=np.zeros_like(counts, dtype=float),
                    where=visits[..., None] > 0)
    observed = (visits > 0) & valid
    return counts, mle, visits, valid, observed


def summary(episodes, counts, mle, visits, valid, observed, world, true_model=None):
    denom = int(valid.sum())
    covered = int(observed.sum())
    n_transitions = sum(len(ep) for ep in episodes)
    print(f'Task: target | size: {world.size}x{world.size} | delta: {world.delta:.1f} '
          f'(level {world.delta_level})')
    print(f'World: {world.scenario} | dynamics: {world.dynamics_version}, seed: {world.dynamics_seed}')
    print(f'Episodes: {len(episodes)} | transitions: {n_transitions}')
    print(f'State-action coverage: {covered}/{denom} = {100 * covered / denom:.1f}%')
    print(f'Pairs with >= 5 samples: {int(((visits >= 5) & valid).sum())}/{denom}')
    print(f'Pairs with >= 10 samples: {int(((visits >= 10) & valid).sum())}/{denom}')
    if covered:
        observed_counts = visits[observed]
        print(f'Samples per covered pair: median={np.median(observed_counts):.1f}, '
              f'min={observed_counts.min()}, max={observed_counts.max()}')
    else:
        print('No compatible Target transitions at this delta. Check the task, delta, '
              'data directory, and dynamics version/seed.')
    if true_model is not None and covered:
        tv = 0.5 * np.abs(mle - true_model).sum(axis=2)
        print(f'Observed-pair mean total variation distance from true model: {tv[observed].mean():.4f}')
        print('True-model comparison is for simulation evaluation only, not for estimating MLE.')


def write_outputs(folder, world, counts, mle, visits, valid, observed, true_model=None):
    folder.mkdir(parents=True, exist_ok=True)
    out_npz = folder / 'target_mle.npz'
    np.savez_compressed(out_npz, T_hat=mle, transition_counts=counts, sample_counts=visits,
                        valid_action_mask=valid, observed_mask=observed,
                        grid_size=np.array(world.size), delta_level=np.array(world.delta_level),
                        dynamics_seed=np.array(world.dynamics_seed),
                        dynamics_version=np.array(world.dynamics_version),
                        world=np.array(world.scenario))
    out_csv = folder / 'state_action_coverage.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['state', 'row', 'col', 'action', 'valid', 'observed', 'samples',
                         'estimated_entropy_nats'])
        for s in range(world.size ** 2):
            for a, name in enumerate(ACTIONS):
                p = mle[s, a]
                positive = p[p > 0]
                entropy = float(-np.sum(positive * np.log(positive))) if observed[s, a] else ''
                r, c = world.to_cell(s)
                writer.writerow([s, r, c, name, int(valid[s, a]), int(observed[s, a]),
                                 int(visits[s, a]), entropy])
    return out_npz, out_csv


def draw_figure(fig, axes, world, state, action, mle, visits, valid, observed, true_model):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    n = world.size
    grid = np.arange(n * n).reshape(n, n)
    arr_counts = visits[:, action].reshape(n, n).astype(float)
    arr_counts[~valid[:, action].reshape(n, n)] = np.nan
    counts_map, heatmap, bar_ax, coverage_ax = axes.flat
    for ax in axes.flat:
        ax.clear()

    counts_map.imshow(arr_counts, cmap='Blues', interpolation='nearest', vmin=0,
                      vmax=max(1, int(visits[:, action].max())))
    for r in range(n):
        for c in range(n):
            s = int(grid[r, c])
            if not valid[s, action]:
                label = '×'
            else:
                label = str(int(visits[s, action]))
            counts_map.text(c, r, label, ha='center', va='center', fontsize=10,
                            color='darkred' if s == state else 'black')
    sr, sc = world.to_cell(state)
    counts_map.add_patch(plt.Rectangle((sc - .48, sr - .48), .96, .96,
                                       fill=False, edgecolor='red', linewidth=2.5))
    counts_map.set_title(f'Samples per state for intended {ACTIONS[action]}\n'
                         '(× = wall-directed action unavailable)')
    counts_map.set_xlabel('Column (click a cell to inspect)')
    counts_map.set_ylabel('Row')

    probability_grid = mle[state, action].reshape(n, n).copy()
    if not observed[state, action]:
        probability_grid[:] = np.nan
    heatmap.imshow(probability_grid, cmap='YlGn', interpolation='nearest', vmin=0, vmax=1)
    for r in range(n):
        for c in range(n):
            v = probability_grid[r, c]
            label = '—' if np.isnan(v) else f'{v:.2f}'
            heatmap.text(c, r, label, ha='center', va='center', fontsize=9)
    heatmap.add_patch(plt.Rectangle((sc - .48, sr - .48), .96, .96,
                                    fill=False, edgecolor='red', linewidth=2.5))
    heatmap.set_title(f'MLE: P(next cell | s={state}, {ACTIONS[action]})\n'
                      f'N = {visits[state, action]}' + ('' if observed[state, action] else ' — UNOBSERVED'))
    heatmap.set_xlabel('Next-state column')
    heatmap.set_ylabel('Next-state row')

    reachable = world._geometric_directions(state)
    names = [ACTIONS[a] for a in reachable]
    successors = [world.moved(state, a) for a in reachable]
    positions = np.arange(len(names))
    est = np.array([mle[state, action, sn] for sn in successors])
    bars = bar_ax.bar(positions - (0.18 if true_model is not None else 0.0), est,
                      width=(0.36 if true_model is not None else 0.7), label='MLE estimates')
    if true_model is not None:
        truth = np.array([true_model[state, action, sn] for sn in successors])
        bar_ax.bar(positions + 0.18, truth, width=0.36, color='tab:orange',
                   alpha=0.8, label='True (simulator)')
        bar_ax.legend(loc='upper right', fontsize=8)
    for i, value in enumerate(est):
        if observed[state, action]:
            bar_ax.text(positions[i] - (0.18 if true_model is not None else 0.0),
                        value + .015, f'{value:.2f}', ha='center', fontsize=8)
    bar_ax.set_ylim(0, 1.12)
    bar_ax.set_xticks(positions, names)
    bar_ax.set_ylabel('Probability')
    bar_ax.set_title('Actual next-cell direction from selected state')
    if not valid[state, action]:
        bar_ax.text(0.5, 0.55, 'Invalid action: points into wall',
                    transform=bar_ax.transAxes, ha='center', fontsize=12, color='crimson')
    elif not observed[state, action]:
        bar_ax.text(0.5, 0.55, 'No data: zero MLE row ≠ zero true probabilities',
                    transform=bar_ax.transAxes, ha='center', fontsize=10, color='crimson')

    cover = observed.sum(axis=1).reshape(n, n)
    coverage_ax.imshow(cover, cmap='viridis', norm=Normalize(0, 4), interpolation='nearest')
    for r in range(n):
        for c in range(n):
            s = int(grid[r, c])
            coverage_ax.text(c, r, f'{cover[r,c]}/{valid[s].sum()}', ha='center',
                             va='center', color='white', fontsize=9, fontweight='bold')
    coverage_ax.add_patch(plt.Rectangle((sc - .48, sr - .48), .96, .96,
                                        fill=False, edgecolor='red', linewidth=2.5))
    coverage_ax.set_title('Coverage: observed / legal actions at each state')
    coverage_ax.set_xlabel('Column')
    coverage_ax.set_ylabel('Row')

    for ax in (counts_map, heatmap, coverage_ax):
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xlim(-.5, n - .5)
        ax.set_ylim(n - .5, -.5)
        ax.set_xticks(np.arange(-.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which='minor', alpha=.4, color='gray')
        ax.tick_params(which='minor', bottom=False, left=False)
    fig.suptitle(f'Target dynamics MLE | {n}×{n} | delta={world.delta:.1f} | '
                 f'state={state}, action={ACTIONS[action]}', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])


def visualize(world, mle, visits, valid, observed, output_path, state, action,
              show=False, true_model=None):
    if not show:
        # Headless run supports PNG generation in SSH/CI environments.
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    selection = {'state': state, 'action': action}

    def render():
        draw_figure(fig, axes, world, selection['state'], selection['action'],
                    mle, visits, valid, observed, true_model)
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is not axes[0, 0] and event.inaxes is not axes[0, 1] and event.inaxes is not axes[1, 1]:
            return
        if event.xdata is None or event.ydata is None:
            return
        col, row = int(round(event.xdata)), int(round(event.ydata))
        if 0 <= row < world.size and 0 <= col < world.size:
            selection['state'] = world.to_id((row, col))
            if not valid[selection['state'], selection['action']]:
                selection['action'] = world.valid_actions(selection['state'])[0]
            render()

    def on_key(event):
        key = (event.key or '').lower()
        actions = {'up': 0, 'right': 1, 'down': 2, 'left': 3,
                   'w': 0, 'd': 1, 's': 2, 'a': 3}
        if key in actions:
            selection['action'] = actions[key]
            render()

    render()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches='tight')
    print(f'PNG: {output_path}')
    if show:
        fig.canvas.mpl_connect('button_press_event', on_click)
        fig.canvas.mpl_connect('key_press_event', on_key)
        print('Interactive viewer: click grid cells, use WASD/arrow keys to change preview action.')
        plt.show()
    else:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--world', default=CLASSIC, choices=WORLD_NAMES)
    parser.add_argument('--grid-size', type=int, choices=GRID_SIZES, default=None, help='Classic world only (default 5)')
    parser.add_argument('--delta-level', type=int, choices=range(11), default=5)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-root', type=Path, default=LOCAL_RESULTS_ROOT / 'mle')
    parser.add_argument('--state', type=int, default=None, help='State index, row-major')
    parser.add_argument('--action', choices=ACTIONS, default='UP')
    parser.add_argument('--show', action='store_true', help='Open interactive matplotlib viewer')
    parser.add_argument('--compare-true', action='store_true', help='Overlay true simulator probabilities for diagnostics')
    parser.add_argument('--dynamics-seed', type=int, default=DEFAULT_DYNAMICS_SEED)
    args = parser.parse_args(argv)
    try:
        args.grid_size = default_grid_size(args.world, args.grid_size)
    except ValueError as e:
        parser.error(str(e))

    world = GridWorld(size=args.grid_size, delta_level=args.delta_level,
                      task='target', dynamics_seed=args.dynamics_seed, scenario=args.world)
    episodes = load_trajectories(root=args.data_root, grid_size=args.grid_size,
                                 task='target', delta_level=args.delta_level,
                                 dynamics_seed=args.dynamics_seed, world=args.world)
    counts, mle, visits, valid, observed = estimate(episodes, world)
    true_model = world.transition_tensor() if args.compare_true else None
    summary(episodes, counts, mle, visits, valid, observed, world, true_model)
    layout = f'grid_{args.grid_size}x{args.grid_size}' if args.world == CLASSIC else args.world
    folder = args.output_root / layout / f'delta_{args.delta_level:02d}'
    out_npz, out_csv = write_outputs(folder, world, counts, mle, visits, valid, observed)
    print(f'MLE model: {out_npz}\nCoverage CSV: {out_csv}')

    state = args.state if args.state is not None else world.to_id(world.start)
    if not 0 <= state < world.size ** 2:
        parser.error(f'--state must be between 0 and {world.size**2 - 1}')
    action = ACTIONS.index(args.action)
    if args.state is None and not world.is_valid_action(state, action):
        action = world.valid_actions(state)[0]
    output_path = folder / f'mle_visualization_state_{state}_action_{ACTIONS[action].lower()}.png'
    visualize(world, mle, visits, valid, observed, output_path, state, action,
              show=args.show, true_model=true_model)


if __name__ == '__main__':
    main()
