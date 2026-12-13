"""Summarize the (alpha, beta) grid search in results/hyperparameter_search.csv.

Usage: python analyze_search.py [results_dir]
Writes search_tables.md and search_heatmaps.png into results_dir.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

AIRL_ALPHA = 4.0  # 1 / AIRL training temperature 0.25


def load(results):
    rows = list(csv.DictReader((results / 'hyperparameter_search.csv').open(encoding='utf-8')))
    by_delta = defaultdict(list)
    for r in rows:
        by_delta[float(r['delta_level'])].append({k: float(v) for k, v in r.items()})
    return by_delta


def grid(rows, key):
    alphas = sorted({r['alpha'] for r in rows})
    betas = sorted({r['beta'] for r in rows})
    table = np.full((len(alphas), len(betas)), np.nan)
    for r in rows:
        table[alphas.index(r['alpha']), betas.index(r['beta'])] = r[key]
    return alphas, betas, table


def markdown(by_delta):
    lines = ['# Alpha/beta grid search (tuning rollouts)', '',
             'Each cell: mean return / Goal A success % on the tuning seed. '
             '**Bold** = selected (max mean return).', '']
    lines += ['| delta | best alpha | best beta | best return | best success | '
              'best beta=0 (alpha) | return gain from beta | runner-up within 0.01 return |',
              '|---|---|---|---|---|---|---|---|']
    for level in sorted(by_delta):
        rows = by_delta[level]
        best = max(rows, key=lambda r: r['mean_return'])
        best0 = max((r for r in rows if r['beta'] == 0), key=lambda r: r['mean_return'])
        close = sorted((r for r in rows if best['mean_return'] - r['mean_return'] <= 0.01 and r is not best),
                       key=lambda r: -r['mean_return'])
        near = ', '.join(f"({r['alpha']:g},{r['beta']:g})" for r in close) or '-'
        lines.append(f"| {level / 10:.1f} | {best['alpha']:g} | {best['beta']:g} | {best['mean_return']:+.3f} | "
                     f"{best['goal_a_success_rate']:.1%} | {best0['mean_return']:+.3f} ({best0['alpha']:g}) | "
                     f"{best['mean_return'] - best0['mean_return']:+.3f} | {near} |")
    for level in sorted(by_delta):
        rows = by_delta[level]
        alphas, betas, ret = grid(rows, 'mean_return')
        _, _, succ = grid(rows, 'goal_a_success_rate')
        bi, bj = np.unravel_index(np.nanargmax(ret), ret.shape)
        lines += ['', f'## delta = {level / 10:.1f}', '',
                  '| alpha \\ beta | ' + ' | '.join(f'{b:g}' for b in betas) + ' |',
                  '|---' * (len(betas) + 1) + '|']
        for i, a in enumerate(alphas):
            cells = []
            for j in range(len(betas)):
                cell = f'{ret[i, j]:+.3f} / {succ[i, j]:.1%}'
                cells.append(f'**{cell}**' if (i, j) == (bi, bj) else cell)
            label = f'{a:g}' + (' (AIRL)' if a == AIRL_ALPHA else '')
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def heatmaps(by_delta, path):
    levels = sorted(by_delta)
    fig, axes = plt.subplots(2, (len(levels) + 1) // 2, figsize=(5 * ((len(levels) + 1) // 2), 9))
    for ax, level in zip(axes.flat, levels):
        alphas, betas, ret = grid(by_delta[level], 'mean_return')
        im = ax.imshow(ret, cmap='viridis', aspect='auto')
        bi, bj = np.unravel_index(np.nanargmax(ret), ret.shape)
        for i in range(len(alphas)):
            for j in range(len(betas)):
                ax.text(j, i, f'{ret[i, j]:.2f}', ha='center', va='center', fontsize=8,
                        color='red' if (i, j) == (bi, bj) else 'white',
                        fontweight='bold' if (i, j) == (bi, bj) else 'normal')
        ax.set_xticks(range(len(betas)), [f'{b:g}' for b in betas])
        ax.set_yticks(range(len(alphas)), [f'{a:g}' for a in alphas])
        ax.set_xlabel('beta (uncertainty penalty)')
        ax.set_ylabel('alpha (greediness)')
        ax.set_title(f'delta = {level / 10:.1f}: tuning mean return')
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in list(axes.flat)[len(levels):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results'
    by_delta = load(results)
    (results / 'search_tables.md').write_text(markdown(by_delta), encoding='utf-8')
    heatmaps(by_delta, results / 'search_heatmaps.png')
    print(f'Wrote {results / "search_tables.md"} and {results / "search_heatmaps.png"}')


if __name__ == '__main__':
    main()
