"""Figures for run_experiment.py. Every function writes one PNG into <output>/figures/."""
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from airl_transfer.environment import GridWorld  # noqa: E402

ARROWS = {0: (0, -0.32), 1: (0.32, 0), 2: (0, 0.32), 3: (-0.32, 0)}  # dx, dy in image coords
METHOD_STYLE = {
    'bc': ('tab:gray', '-'), 'airl': ('tab:blue', '-'), 'airl_greedy': ('tab:cyan', ':'),
    'alpha_only': ('tab:purple', '--'), 'proposed': ('tab:red', '-'), 'value_shift': ('tab:brown', '-'), 'count_penalty': ('tab:orange', '--'),
    'pessimistic_replan': ('tab:green', '-'), 'oracle_entropy': ('black', ':'), 'oracle_replan': ('black', '--'),
}


def cell_slip(world):
    """Mean slip over legal actions from each cell (what a player experiences there)."""
    n = world.size
    grid = np.zeros((n, n))
    for s in range(n * n):
        acts = world.valid_actions(s)
        grid[world.to_cell(s)] = np.mean([world.slip_probability(s, a) for a in acts])
    return grid


def mark_cells(ax, world, hazards=None, show_goal_b=True):
    hazards = world.hazards if hazards is None else hazards
    for r, c in hazards:
        ax.text(c, r, 'X', ha='center', va='center', color='red', fontsize=14, fontweight='bold')
    for r, c in world.starts:
        ax.text(c, r, 'S', ha='center', va='center', color='blue', fontsize=12, fontweight='bold')
    ax.text(world.goal_a[1], world.goal_a[0], 'A', ha='center', va='center', color='darkgreen',
            fontsize=13, fontweight='bold')
    if show_goal_b:
        ax.text(world.goal_b[1], world.goal_b[0], 'B', ha='center', va='center', color='purple',
                fontsize=13, fontweight='bold')


def grid_axes(ax, n, title):
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(labelsize=7, which='both', length=0)


def draw_arrows(ax, policy, world, skip, color='k'):
    for s in range(world.size ** 2):
        if skip[s] or policy[s].sum() <= 0:
            continue
        r, c = world.to_cell(s)
        for a in range(4):
            p = policy[s, a]
            if p >= 0.15:
                dx, dy = ARROWS[a]
                ax.arrow(c, r, dx * p, dy * p, head_width=0.08 + 0.1 * p, length_includes_head=True,
                         color=color, alpha=min(1.0, 0.3 + p), linewidth=0.5)


def save(fig, path, figures, log):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    figures.append(path.name)
    log(f'  figure: figures/{path.name}')


def visitation(episodes, n):
    counts = np.zeros(n * n)
    for ep in episodes:
        if ep:
            counts[int(ep[0][0])] += 1
        for step in ep:
            counts[int(step[2])] += 1
    return counts


# ----------------------------------------------------------------------------- figures
def plot_layout(out, args, source, levels, figures, log):
    worlds = [('World A\n(source demos: Goal A)', source)]
    for lvl in sorted(set(levels) | {10}):
        worlds.append((f'World B, delta={lvl / 10:.1f}\n(target demos: Goal B)',
                       GridWorld(args.grid_size, lvl, 'target', dynamics_seed=args.dynamics_seed, scenario=args.world)))
    vmax = max(cell_slip(w).max() for _, w in worlds) or 1.0
    fig, axes = plt.subplots(1, len(worlds), figsize=(3.6 * len(worlds), 3.9))
    for ax, (title, w) in zip(np.atleast_1d(axes), worlds):
        slip = cell_slip(w)
        im = ax.imshow(slip, cmap='Blues', vmin=0, vmax=vmax)
        for (r, c), v in np.ndenumerate(slip):
            ax.text(c, r + 0.33, f'{v:.2f}', ha='center', va='center', fontsize=6, color='dimgray')
        mark_cells(ax, w)
        grid_axes(ax, w.size, title)
    fig.colorbar(im, ax=axes, shrink=0.7, label='mean slip probability')
    fig.suptitle(f'{args.world}: S=start, X=hazard, A/B=goals, shading=slip', fontsize=10)
    fig.savefig(out / 'figures' / 'layout.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    figures.append('layout.png')
    log('  figure: figures/layout.png')


def plot_demonstrations(out, source, source_episodes, per_level, figures, log):
    panels = [('Source demos\n(World A, Goal A)', source, source_episodes)]
    panels += [(f'Target demos delta={lvl / 10:.1f}\n(World B, Goal B)', d['world'], d['episodes'])
               for lvl, d in sorted(per_level.items())]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6))
    for ax, (title, w, eps) in zip(np.atleast_1d(axes), panels):
        v = visitation(eps, w.size).reshape(w.size, w.size)
        ax.imshow(v, cmap='Greens')
        mark_cells(ax, w)
        grid_axes(ax, w.size, f'{title}\n{len(eps)} episodes')
    save(fig, out / 'figures' / 'demonstrations.png', figures, log)


def plot_airl_training(out, history, figures, log):
    if not history:
        return
    it = [h['iteration'] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    axes[0].plot(it, [h['discriminator_loss'] for h in history])
    axes[0].set_title('discriminator loss')
    for key, label in (('goal_rate', 'goal'), ('wumpus_rate', 'hazard'), ('timeout_rate', 'timeout')):
        axes[1].plot(it, [h[key] for h in history], label=label)
    axes[1].set_title('generator outcomes (World A)')
    axes[1].legend(fontsize=7)
    axes[2].plot(it, [h['avg_return'] for h in history])
    axes[2].set_title('generator mean return')
    for ax in axes:
        ax.set_xlabel('iteration')
    save(fig, out / 'figures' / 'airl_training.png', figures, log)


def plot_airl_policy(out, source, model, bc, figures, log):
    n = source.size
    terminal = np.zeros(n * n, dtype=bool)
    terminal[source.hazard_ids + [source.to_id(source.goal)]] = True
    g = np.where(source.action_mask(), model['reward'], np.nan)
    V = model['V'].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    im = axes[0].imshow(np.nanmax(g, axis=1).reshape(n, n), cmap='viridis')
    fig.colorbar(im, ax=axes[0], shrink=0.7)
    grid_axes(axes[0], n, 'AIRL reward max_a g(s,a)')
    im = axes[1].imshow(np.where(terminal, np.nan, V).reshape(n, n), cmap='viridis')
    fig.colorbar(im, ax=axes[1], shrink=0.7)
    draw_arrows(axes[1], model['policy'], source, terminal, color='white')
    grid_axes(axes[1], n, 'AIRL V(s) + policy softmax(Q/T)')
    axes[2].imshow(np.zeros((n, n)), cmap='Greys', vmin=0, vmax=1)
    draw_arrows(axes[2], bc, source, terminal)
    grid_axes(axes[2], n, 'BC policy (source demos)')
    for ax in axes:
        mark_cells(ax, source, show_goal_b=False)
    save(fig, out / 'figures' / 'airl_policy.png', figures, log)


def plot_uncertainty(out, level, d, figures, log):
    w, ctx = d['world'], d['ctx']
    n, valid = w.size, d['eval_world'].action_mask()

    def per_cell(arr):
        return np.where(valid, arr, -np.inf).max(axis=1).reshape(n, n)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    vmax = max(np.nanmax(np.where(valid, ctx['U_hat'], np.nan)), np.nanmax(np.where(valid, ctx['U_true'], np.nan)))
    for ax, key, title in ((axes[0], 'U_hat', 'estimated U_B (max over actions)'),
                           (axes[1], 'U_true', 'true B entropy (max over actions)')):
        im = ax.imshow(per_cell(ctx[key]), cmap='magma', vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, shrink=0.7)
        mark_cells(ax, w)
        grid_axes(ax, n, title)
    im = axes[2].imshow(ctx['counts'].sum(axis=1).reshape(n, n), cmap='Greens')
    fig.colorbar(im, ax=axes[2], shrink=0.7)
    mark_cells(axes[2], w)
    grid_axes(axes[2], n, 'target-demo samples per state')
    m = valid & (ctx['counts'] > 0)
    axes[3].scatter(ctx['U_true'][m], ctx['U_hat'][m], s=8 + 2 * np.sqrt(ctx['counts'][m]), alpha=0.6, label='observed')
    axes[3].scatter(ctx['U_true'][valid & ~m], ctx['U_hat'][valid & ~m], s=8, alpha=0.3, c='gray', label='unobserved')
    axes[3].plot([0, vmax], [0, vmax], 'k--', lw=0.8)
    axes[3].set_xlabel('true entropy')
    axes[3].set_ylabel('estimated entropy')
    axes[3].legend(fontsize=7)
    axes[3].set_title('per state-action estimate vs truth', fontsize=9)
    fig.suptitle(f'Uncertainty of World B at delta={level / 10:.1f}', fontsize=10)
    save(fig, out / 'figures' / f'uncertainty_d{level:02d}.png', figures, log)


def plot_search(out, level, search_rows, figures, log):
    rows = [r for r in search_rows if r['delta_level'] == level and r['beta'] is not None]
    methods = [m for m in ('proposed', 'value_shift', 'count_penalty', 'pessimistic_replan', 'oracle_entropy')
               if any(r['method'] == m for r in rows)]
    if not methods:
        return
    fig, axes = plt.subplots(2, len(methods), figsize=(3.6 * len(methods), 6.4), squeeze=False)
    for j, m in enumerate(methods):
        sub = [r for r in rows if r['method'] == m]
        alphas = sorted({r['alpha'] for r in sub})
        betas = sorted({r['beta'] for r in sub})
        best = None
        for i, (key, title, cmap) in enumerate((('mean_return', 'mean return', 'viridis'),
                                                ('goal_a_success_rate', 'success', 'viridis'))):
            grid = np.full((len(alphas), len(betas)), np.nan)
            for r in sub:
                grid[alphas.index(r['alpha']), betas.index(r['beta'])] = r[key]
            ax = axes[i, j]
            im = ax.imshow(grid, cmap=cmap, aspect='auto', origin='lower')
            if best is None:  # selection is by mean return; mark it on both rows
                best = np.unravel_index(np.nanargmax(grid), grid.shape)
            ax.scatter(best[1], best[0], marker='*', s=120, c='red')
            ax.set_xticks(range(len(betas)), [f'{b:g}' for b in betas], fontsize=7)
            ax.set_yticks(range(len(alphas)), [f'{a:g}' for a in alphas], fontsize=7)
            ax.set_xlabel('beta')
            ax.set_ylabel('alpha')
            ax.set_title(f'{m}: {title}', fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f'Tuning grid at delta={level / 10:.1f} (tuning rollouts; star = selected by mean return)', fontsize=10)
    save(fig, out / 'figures' / f'search_d{level:02d}.png', figures, log)


def plot_comparison(out, comparison_rows, figures, log):
    methods = list(dict.fromkeys(r['method'] for r in comparison_rows))
    panels = (('goal_a_success_rate', 'success_ci95', 'Goal A success rate'),
              ('hazard_rate', 'hazard_ci95', 'hazard rate'),
              ('mean_steps_to_goal', None, 'mean steps to goal (successes)'),
              ('mean_return', 'return_se', 'mean return'))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (key, err, title) in zip(axes, panels):
        for m in methods:
            rows = sorted((r for r in comparison_rows if r['method'] == m), key=lambda r: r['delta'])
            x = [r['delta'] for r in rows]
            y = [r[key] for r in rows]
            e = [r[err] * (1.96 if err == 'return_se' else 1) for r in rows] if err else None
            color, ls = METHOD_STYLE.get(m, (None, '-'))
            ax.errorbar(x, y, yerr=e, label=m, color=color, linestyle=ls, marker='o', ms=3, capsize=2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('delta')
    axes[0].legend(fontsize=7)
    fig.suptitle('Transfer: Goal A in World B (test rollouts, 95% CI; oracle_* use privileged info)', fontsize=10)
    save(fig, out / 'figures' / 'comparison.png', figures, log)

    levels = sorted({r['delta_level'] for r in comparison_rows})
    fig, axes = plt.subplots(1, len(levels), figsize=(4.5 * len(levels), 4), squeeze=False)
    for ax, lvl in zip(axes[0], levels):
        rows = [r for r in comparison_rows if r['delta_level'] == lvl]
        names = [r['method'] for r in rows]
        bottom = np.zeros(len(rows))
        for key, color in (('goal_a_success_rate', 'tab:green'), ('hazard_rate', 'tab:red'),
                           ('timeout_rate', 'tab:gray')):
            vals = np.array([r[key] for r in rows])
            ax.bar(names, vals, bottom=bottom, color=color, label=key.replace('_rate', '').replace('goal_a_', 'goal '))
            bottom += vals
        ax.set_title(f'outcomes, delta={lvl / 10:.1f}', fontsize=10)
        ax.tick_params(axis='x', rotation=60, labelsize=7)
    axes[0][0].legend(fontsize=7)
    save(fig, out / 'figures' / 'outcomes.png', figures, log)


def plot_rollouts(out, level, d, figures, log):
    w, runs, policies = d['eval_world'], d['runs'], d['policies']
    n = w.size
    terminal = np.zeros(n * n, dtype=bool)
    terminal[w.hazard_ids + [w.to_id(w.goal)]] = True
    methods = list(runs)
    cols = min(3, len(methods))
    rows = math.ceil(len(methods) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.flat[len(methods):]:
        ax.axis('off')
    for ax, m in zip(axes.flat, methods):
        visits = runs[m]['visits'] / max(1, runs[m]['outcome'].size)
        ax.imshow(np.log1p(visits).reshape(n, n), cmap='Greens')
        draw_arrows(ax, policies[m], w, terminal)
        mark_cells(ax, w)
        success = (runs[m]['outcome'] == 'goal_a').mean()
        hazard = (runs[m]['outcome'] == 'hazard').mean()
        a, b = d['chosen'][m]
        params = '' if a is None else f' a={a:g} b={b:g}'
        grid_axes(ax, n, f'{m}{params}\nsuccess {success:.0%} hazard {hazard:.0%}')
    fig.suptitle(f'Policies (arrows) and visitation (log, green) in World B, delta={level / 10:.1f}, pursuing Goal A',
                 fontsize=10)
    save(fig, out / 'figures' / f'rollouts_d{level:02d}.png', figures, log)


def make_all_plots(out, args, source, model, history, source_episodes, per_level, comparison_rows,
                   search_rows, log):
    figures = []
    log('\nWriting figures ...')
    plot_layout(out, args, source, list(per_level), figures, log)
    plot_demonstrations(out, source, source_episodes, per_level, figures, log)
    plot_airl_training(out, history, figures, log)
    from airl_transfer.transfer_policy import source_bc_policy
    from airl_transfer.train_airl import terminal_states
    bc, _ = source_bc_policy(source_episodes, source.action_mask(), terminal_states(source))
    plot_airl_policy(out, source, model, bc, figures, log)
    if comparison_rows:
        plot_comparison(out, comparison_rows, figures, log)
    for level, d in sorted(per_level.items()):
        plot_uncertainty(out, level, d, figures, log)
        plot_search(out, level, search_rows, figures, log)
        plot_rollouts(out, level, d, figures, log)
    return figures
