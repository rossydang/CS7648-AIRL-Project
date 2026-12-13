"""Markdown report for run_experiment.py."""
import math


def fmt(x, pct=False, digits=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '-'
    return f'{x:.1%}' if pct else f'{x:.{digits}g}' if isinstance(x, float) else str(x)


def table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines)


def write_report(out, args, spec, demo_rows, world_a_rows, comparison_rows, figures, config):
    md = [f'# Transfer experiment: `{args.world}`', '']
    if spec:
        md += [f'**{spec.title}.** {spec.description}', '', f'**Question:** {spec.question}', '']
    else:
        md += [f'Classic {args.grid_size}x{args.grid_size} Wumpus world (KL-calibrated dynamics).', '']
    md += ['Transfer task: pursue **Goal A in World B** (B dynamics at the given delta, B hazards, B start '
           'states; Goal B is an ordinary cell). Source policy and BC come from World A demos; World B is only '
           'known through demos of the *other* goal (Goal B).', '',
           f'Command: `{config["command"] if isinstance(config["command"], str) else " ".join(config["command"])}`  ',
           f'Git commit: `{config["git"]["commit"] or "unknown"}`'
           + (' (working tree had uncommitted changes)' if config['git']['status_short'] else '') + '  ',
           f'Runtime: {config["runtime_seconds"]} s, tune {args.tune_episodes} episodes (seed {args.tune_seed}), '
           f'test {args.test_episodes} episodes (seed {args.test_seed}), max {args.max_steps} steps.', '']

    md += ['## Demonstrations', '', table(
        ['demos', 'delta', 'episodes', 'transitions', 'goal', 'hazard', 'unfinished', 'mean len', 'coverage (s,a)'],
        [[r['demos'], r['delta_level'] / 10, r['episodes'], r['transitions'], r['goal_reached'], r['hazard_hit'],
          r['unfinished'], fmt(r['mean_length']), f'{r["state_action_coverage"]}/{r["legal_state_actions"]}']
         for r in demo_rows]), '']

    md += ['## Sanity check: World A, Goal A', '', table(
        ['method', 'success', 'hazard', 'steps to goal', 'return'],
        [[r['method'], fmt(r['goal_a_success_rate'], True), fmt(r['hazard_rate'], True),
          fmt(r['mean_steps_to_goal']), fmt(r['mean_return'])] for r in world_a_rows]), '']

    md += ['## Results: Goal A in World B (test rollouts)', '',
           'Parameters were selected by mean return on the tuning rollouts and re-evaluated on independent test '
           'rollouts. `oracle_*` rows use privileged knowledge of the true World B and are upper references, '
           'not competitors.', '']
    for level in sorted({r['delta_level'] for r in comparison_rows}):
        rows = [r for r in comparison_rows if r['delta_level'] == level]
        md += [f'### delta = {level / 10:.1f}', '', table(
            ['method', 'alpha', 'beta', 'success ±95%', 'hazard', 'timeout', 'steps to goal', 'return',
             'Δ success vs AIRL', 'Δ success vs BC', 'TV from AIRL'],
            [[('*' + r['method'] + '*') if r['privileged'] else r['method'], fmt(r['alpha']), fmt(r['beta']),
              f'{r["goal_a_success_rate"]:.1%} ± {r["success_ci95"]:.1%}', fmt(r['hazard_rate'], True),
              fmt(r['timeout_rate'], True), fmt(r['mean_steps_to_goal']), f'{r["mean_return"]:+.3f}',
              f'{r["diff_vs_airl_goal_a_success_rate"]:+.1%}' if 'diff_vs_airl_goal_a_success_rate' in r else '-',
              f'{r["diff_vs_bc_goal_a_success_rate"]:+.1%}' if 'diff_vs_bc_goal_a_success_rate' in r else '-',
              fmt(r['policy_tv_from_airl'])] for r in rows]), '']

    if figures:
        md += ['## Figures', '']
        for name in figures:
            md += [f'### {name}', '', f'![{name}](figures/{name})', '']

    md += ['## Files', '', table(['file', 'contents'], [
        ['comparison.csv', 'one row per (delta, method): chosen parameters, test metrics, CIs, differences vs AIRL/BC'],
        ['search.csv', 'every tuned (method, alpha, beta) on the tuning rollouts'],
        ['episodes.csv', 'every test episode: start, outcome, end state, steps, return'],
        ['uncertainty.csv', 'per (delta, state, action): sample count, U_hat, true entropy, count penalty, value-shift D, source sample count, true slip'],
        ['demonstrations.csv', 'demo statistics and coverage'],
        ['world_a_reference.csv', 'BC/AIRL on their own task in World A'],
        ['deltas/delta_XX/*.npz', 'estimates (U_hat, T_hat, counts, U_true, T_true, D, T_hat_A, W_A), chosen policies, rollout '
                                  'visitation and per-episode arrays'],
        ['airl/', 'trained AIRL model, metadata and training history'],
        ['inputs/data/', 'copy of every demonstration file used (same layout as the data root); manifest.csv has sha256'],
        ['config.json', 'arguments, world spec, git commit, versions, runtime'],
        ['log.txt', 'full console log'],
    ]), '', 'Reproduce from this folder alone: rerun the command above with `--data-root <this folder>/inputs/data` '
            '(add `--reuse-airl <this folder>/airl` to skip AIRL training).', '']
    (out / 'report.md').write_text('\n'.join(md), encoding='utf-8')
