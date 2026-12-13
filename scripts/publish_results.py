"""Publish a curated, git-tracked summary of local experiment runs into results/.

local_results/ (gitignored) keeps everything a run produces. This script copies only
what is worth committing -- run setup, the comparison table, the demo manifest and the
main_plots/ figures -- and writes a README.md per world and per run.

Examples:
    python scripts/publish_results.py 2026-12-13_beta_sweep
    python scripts/publish_results.py 2026-12-13_full --worlds bridge wumpus
    python scripts/publish_results.py 2026-12-13_beta_sweep --extra local_results/BETA_SWEEP_2026-12-13.md
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

from airl_transfer.paths import LOCAL_RESULTS_ROOT, RESULTS_ROOT

KEY_METHODS = ['bc', 'airl', 'alpha_only', 'proposed', 'count_penalty', 'value_shift',
               'pessimistic_replan', 'oracle_entropy', 'oracle_replan']


def read_comparison(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def pct(x):
    return f'{100 * float(x):.1f}' if x not in ('', None) else ''


def success_table(rows):
    """Markdown table: rows = methods, columns = delta levels, cells = Goal-A success %."""
    deltas = sorted({int(r['delta_level']) for r in rows})
    cell = {(r['method'], int(r['delta_level'])): r for r in rows}
    methods = [m for m in KEY_METHODS if any((m, d) in cell for d in deltas)]
    methods += sorted({r['method'] for r in rows} - set(methods))
    out = ['| method | ' + ' | '.join(f'δ={d}' for d in deltas) + ' | mean |',
           '|---|' + '---:|' * (len(deltas) + 1)]
    for m in methods:
        vals = [cell.get((m, d)) for d in deltas]
        nums = [100 * float(v['goal_a_success_rate']) for v in vals if v]
        mean = f'{sum(nums) / len(nums):.1f}' if nums else ''
        out.append(f'| {m} | ' + ' | '.join(pct(v['goal_a_success_rate']) if v else '' for v in vals)
                   + f' | {mean} |')
    return '\n'.join(out), methods, deltas, cell


def param_table(methods, deltas, cell):
    out = ['| method | ' + ' | '.join(f'δ={d}' for d in deltas) + ' |',
           '|---|' + '---|' * len(deltas)]
    for m in methods:
        vals = [cell.get((m, d)) for d in deltas]
        if not any(v and (v['alpha'] or v['beta']) for v in vals):
            continue
        out.append(f'| {m} | ' + ' | '.join(
            f"α={v['alpha']}, β={v['beta']}" if v else '' for v in vals) + ' |')
    return '\n'.join(out)


def publish_world(run_dir, dest):
    dest.mkdir(parents=True, exist_ok=True)
    config = json.loads((run_dir / 'config.json').read_text())
    config.get('git', {}).pop('status_short', None)  # long, noisy and machine-specific
    (dest / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    shutil.copy2(run_dir / 'comparison.csv', dest / 'comparison.csv')
    manifest = run_dir / 'inputs' / 'manifest.csv'
    if manifest.exists():
        shutil.copy2(manifest, dest / 'demo_manifest.csv')
    plots = run_dir / 'main_plots'
    if plots.is_dir():
        shutil.copytree(plots, dest / 'main_plots', dirs_exist_ok=True)

    rows = read_comparison(run_dir / 'comparison.csv')
    table, methods, deltas, cell = success_table(rows)
    world = config.get('world', {})
    demos = defaultdict(int)
    if manifest.exists():
        with open(manifest, newline='') as f:
            for r in csv.DictReader(f):
                parts = Path(r['file']).parts  # inputs/data/<world>/delta_XX/<task>/file
                demos[(parts[-3], parts[-2])] += 1
    demo_lines = '\n'.join(f'- {d} / {t}: {n} episodes' for (d, t), n in sorted(demos.items()))
    stats = config.get('airl_stats', {})
    plot_lines = '\n'.join(f'![{p.stem}](main_plots/{p.name})'
                           for p in sorted((dest / 'main_plots').glob('*.png'))) \
        if (dest / 'main_plots').is_dir() else '_No main_plots for this run._'

    readme = f"""# {world.get('title', run_dir.parent.name)} — `{run_dir.name}`

{world.get('description', '')}

**Question:** {world.get('question', '')}

## Setup
- Command (paths as recorded at run time): `{config.get('command', '')}`
- Git commit: `{config.get('git', {}).get('commit', '?')}`, Python {config.get('python', '?')}, numpy {config.get('numpy', '?')}
- Finished: {config.get('finished_utc', '?')} ({config.get('runtime_seconds', '?')} s)
- AIRL: {stats.get('expert_episodes', '?')} expert episodes, own-world evaluation {stats.get('evaluation', {})}
- Full arguments: see [config.json](config.json); demo files and checksums: [demo_manifest.csv](demo_manifest.csv)

### Demonstrations
{demo_lines or '_manifest not available_'}

## Goal-A success in World B (%)
{table}

## Selected α, β per δ
{param_table(methods, deltas, cell)}

Full metrics (hazard/timeout rates, steps to goal, returns, CIs, differences vs AIRL/BC): [comparison.csv](comparison.csv)

## Main plots
{plot_lines}
"""
    (dest / 'README.md').write_text(readme)
    return world.get('title', run_dir.parent.name), table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_name', help='run folder name, e.g. 2026-12-13_beta_sweep')
    p.add_argument('--worlds', nargs='*', help='default: every world that has this run')
    p.add_argument('--source', type=Path, default=LOCAL_RESULTS_ROOT / 'experiments')
    p.add_argument('--dest', type=Path, default=RESULTS_ROOT)
    p.add_argument('--extra', nargs='*', type=Path, default=[],
                   help='extra files/folders (e.g. summary .md, combined plots) to copy into the run folder')
    a = p.parse_args()

    worlds = a.worlds or sorted(d.name for d in a.source.iterdir() if (d / a.run_name / 'config.json').exists())
    if not worlds:
        raise SystemExit(f'No runs named {a.run_name} under {a.source}')
    out_root = a.dest / a.run_name
    sections = []
    for w in worlds:
        title, table = publish_world(a.source / w / a.run_name, out_root / w)
        sections.append(f'## [{title}]({w}/README.md) (`{w}`)\n\n{table}\n')
        print(f'published {w}')

    extras = []
    for e in a.extra:
        target = out_root / e.name
        (shutil.copytree(e, target, dirs_exist_ok=True) if e.is_dir() else shutil.copy2(e, target))
        extras.append(f'- [{e.name}]({e.name})')
        print(f'copied {e}')

    (out_root / 'README.md').write_text(
        f'# Run `{a.run_name}`\n\nCurated summary of `local_results/experiments/<world>/{a.run_name}`. '
        'Each world folder has the run setup, the comparison table and the main plots.\n\n'
        + ('### Extras\n' + '\n'.join(extras) + '\n\n' if extras else '')
        + '# Goal-A success in World B (%)\n\n' + '\n'.join(sections))
    print(f'wrote {out_root}')


if __name__ == '__main__':
    main()
