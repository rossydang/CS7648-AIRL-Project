"""Entropy-penalized transfer of a source AIRL policy to Target World B.

Implements the proposed deployment policy

    pi_target(a|s) = softmax_a( alpha * Q_A(s,a) - beta * U_B(s,a) ),
    U_B(s,a)       = -sum_s' T_B_hat(s'|s,a) log T_B_hat(s'|s,a),

where Q_A comes from the trained source AIRL model and T_B_hat is estimated
from Target World demonstrations of the *different* Goal B task.

T_B_hat is the posterior mean of a symmetric Dirichlet(prior) over the legal
successors of (s,a). With prior > 0, unobserved pairs get the uniform (maximum
entropy) distribution and pairs seen only once are not treated as
deterministic. With prior = 0 the raw MLE is used and unobserved legal pairs
are assigned the maximum entropy log(#successors).

The stored AIRL policy equals softmax(Q_A / temperature), so alpha =
1/temperature with beta = 0 reproduces the unmodified AIRL baseline exactly.

Examples:
    python transfer_policy.py --grid-size 5 --tune-episodes 500 --test-episodes 2000
    python transfer_policy.py --delta-levels 5 10 --alphas 4 --betas 0 1 2
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from collect import DATA_ROOT, load_trajectories, transition_counts
from environment import DEFAULT_DYNAMICS_SEED, GRID_SIZES, GridWorld
from policy import behavior_clone
from run_airl_policy import configure_evaluation_world, evaluate, load_policy, summarize

ROOT = Path(__file__).resolve().parent


def successor_mask(world):
    """[s, a, s'] True where s' is a legal outcome of legal action a in s."""
    ns = world.size ** 2
    mask = np.zeros((ns, 4, ns), dtype=bool)
    for s in range(ns):
        reachable = [world.moved(s, d) for d in world.valid_actions(s)]
        for a in world.valid_actions(s):
            mask[s, a, reachable] = True
    return mask


def target_uncertainty(episodes, world, prior=1.0):
    """Return (U_B, T_B_hat, sample_counts) estimated from target demonstrations."""
    if prior < 0:
        raise ValueError('prior must be nonnegative')
    ns = world.size ** 2
    valid = world.action_mask()
    support = successor_mask(world)
    counts = transition_counts(episodes, ns).astype(float)
    if np.any(counts[~support] > 0):
        raise ValueError('Demonstrations contain transitions outside the legal successor set')
    pseudo = counts + prior * support
    totals = pseudo.sum(axis=2, keepdims=True)
    T_hat = np.divide(pseudo, totals, out=np.zeros_like(pseudo), where=totals > 0)
    log_T = np.log(np.where(T_hat > 0, T_hat, 1.0))
    U = -(T_hat * log_T).sum(axis=2)
    n = counts.sum(axis=2)
    unobserved = valid & (n == 0)
    U[unobserved] = np.log(support.sum(axis=2)[unobserved])
    U[~valid] = 0.0
    return U, T_hat, n.astype(np.int64)


def transfer_policy(Q, U, action_mask, terminal_mask, alpha, beta):
    """softmax(alpha*Q - beta*U) over legal actions; terminal rows are zero."""
    act = action_mask & ~terminal_mask[:, None] & np.isfinite(Q)
    logits = np.where(act, alpha * np.where(act, Q, 0.0) - beta * U, -np.inf)
    peak = np.max(logits, axis=1, keepdims=True)
    peak[~act.any(axis=1)] = 0.0
    weights = np.where(act, np.exp(logits - peak), 0.0)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def source_bc_policy(episodes, action_mask, terminal_mask):
    """Unmodified frequency BC from source demos; unvisited states act uniformly over legal actions."""
    counts = np.array(behavior_clone(episodes, action_mask.shape[0])['state_action_counts'], dtype=float)
    if np.any(counts[~action_mask] > 0):
        raise ValueError('Source demonstrations contain wall-directed actions')
    unvisited = counts.sum(axis=1) == 0
    counts[unvisited] = action_mask[unvisited]
    counts[terminal_mask] = 0.0
    total = counts.sum(axis=1, keepdims=True)
    policy = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    return policy, int((unvisited & ~terminal_mask).sum())


def evaluate_policy(policy, size, level, dynamics_seed, seed, episodes, max_steps):
    world = configure_evaluation_world(size, 'target', level, dynamics_seed, seed=seed)
    return summarize(evaluate(world, policy, episodes, max_steps, seed=seed + 1))


def proportion_ci(p, n):
    return 1.96 * np.sqrt(max(p * (1 - p), 1e-12) / n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grid-size', type=int, default=5, choices=GRID_SIZES)
    ap.add_argument('--model', type=Path, default=None, help='Path to trained airl_model.npz')
    ap.add_argument('--data-root', type=Path, default=DATA_ROOT)
    ap.add_argument('--dynamics-seed', type=int, default=DEFAULT_DYNAMICS_SEED)
    ap.add_argument('--delta-levels', type=int, nargs='*', default=None,
                    help='Default: every level with target demonstrations')
    ap.add_argument('--alphas', type=float, nargs='+', default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument('--betas', type=float, nargs='+', default=[0, 0.5, 1, 2, 4, 8])
    ap.add_argument('--prior', type=float, default=1.0, help='Dirichlet pseudo-count per legal successor')
    ap.add_argument('--tune-episodes', type=int, default=500)
    ap.add_argument('--test-episodes', type=int, default=2000)
    ap.add_argument('--max-steps', type=int, default=60)
    ap.add_argument('--tune-seed', type=int, default=1000)
    ap.add_argument('--test-seed', type=int, default=5000)
    ap.add_argument('--output', type=Path, default=ROOT / 'transfer_results')
    args = ap.parse_args(argv)
    if args.tune_episodes < 1 or args.test_episodes < 1 or args.max_steps < 1:
        ap.error('episodes and max-steps must be positive')

    size = args.grid_size
    model_file = args.model or (ROOT / 'policies' / f'grid_{size}x{size}' / 'airl_source' / 'airl_model.npz')
    source = configure_evaluation_world(size, 'source', 0, args.dynamics_seed, seed=0)
    baseline = load_policy(model_file, source)
    with np.load(model_file, allow_pickle=False) as data:
        Q = np.asarray(data['Q'], dtype=float)
    metadata = json.loads(model_file.with_name('airl_policy.json').read_text(encoding='utf-8'))
    temperature = float(metadata['config']['temperature'])
    valid = source.action_mask()
    terminal = np.zeros(size ** 2, dtype=bool)
    terminal[[source.to_id(source.goal_a), source.to_id(source.wumpus)]] = True
    source_episodes = load_trajectories(args.data_root, size, 'source', dynamics_seed=args.dynamics_seed)
    bc, bc_unvisited = source_bc_policy(source_episodes, valid, terminal)

    levels = args.delta_levels
    if levels is None:
        levels = [lvl for lvl in range(11)
                  if load_trajectories(args.data_root, size, 'target', lvl, dynamics_seed=args.dynamics_seed)]
    if not levels:
        raise SystemExit('No target demonstrations found.')

    print(f'Baseline = AIRL policy, equivalent to alpha={1 / temperature:g}, beta=0')
    print(f'BC = source behavior cloning from {len(source_episodes)} episodes '
          f'({bc_unvisited} unvisited nonterminal states act uniformly)')
    print(f'Tuning on seed {args.tune_seed} ({args.tune_episodes} eps); '
          f'testing on seed {args.test_seed} ({args.test_episodes} eps)\n')
    grid_rows, result_rows = [], []
    for level in levels:
        world = GridWorld(size=size, task='target', delta_level=level, dynamics_seed=args.dynamics_seed)
        episodes = load_trajectories(args.data_root, size, 'target', level, dynamics_seed=args.dynamics_seed)
        U, _, n = target_uncertainty(episodes, world, prior=args.prior)
        coverage = int(((n > 0) & valid).sum())

        best = best_alpha_only = None
        for alpha in args.alphas:
            for beta in sorted(set(args.betas) | {0.0}):
                pi = transfer_policy(Q, U, valid, terminal, alpha, beta)
                stats = evaluate_policy(pi, size, level, args.dynamics_seed, args.tune_seed,
                                        args.tune_episodes, args.max_steps)
                grid_rows.append({'delta_level': level, 'alpha': alpha, 'beta': beta, **stats})
                if best is None or stats['mean_return'] > best[2]['mean_return']:
                    best = (alpha, beta, stats)
                if beta == 0 and (best_alpha_only is None
                                  or stats['mean_return'] > best_alpha_only[1]['mean_return']):
                    best_alpha_only = (alpha, stats)
        alpha, beta, _ = best
        alpha0 = best_alpha_only[0]

        tuned = transfer_policy(Q, U, valid, terminal, alpha, beta)
        # Ablation: same target-rollout tuning budget, but no demonstration-based uncertainty penalty.
        greedier = transfer_policy(Q, U, valid, terminal, alpha0, 0.0)
        base = evaluate_policy(baseline, size, level, args.dynamics_seed, args.test_seed,
                               args.test_episodes, args.max_steps)
        ours = evaluate_policy(tuned, size, level, args.dynamics_seed, args.test_seed,
                               args.test_episodes, args.max_steps)
        ablation = evaluate_policy(greedier, size, level, args.dynamics_seed, args.test_seed,
                                   args.test_episodes, args.max_steps)
        cloned = evaluate_policy(bc, size, level, args.dynamics_seed, args.test_seed,
                                 args.test_episodes, args.max_steps)
        tv = 0.5 * np.abs(tuned - baseline).sum(axis=1)[~terminal].mean()
        n_test = args.test_episodes
        row = {'delta_level': level, 'delta': level / 10, 'demo_episodes': len(episodes),
               'coverage': f'{coverage}/{int(valid.sum())}', 'alpha': alpha, 'beta': beta,
               'alpha_only_alpha': alpha0, 'mean_policy_tv_from_airl': tv}
        for key in ('goal_a_success_rate', 'wumpus_collision_rate', 'timeout_rate',
                    'mean_episode_length', 'mean_steps_to_goal', 'std_steps_to_goal', 'mean_return'):
            row[f'airl_{key}'] = base[key]
            row[f'bc_{key}'] = cloned[key]
            row[f'alpha_only_{key}'] = ablation[key]
            row[f'transfer_{key}'] = ours[key]
            row[f'diff_{key}'] = ours[key] - base[key]
            row[f'diff_vs_bc_{key}'] = ours[key] - cloned[key]
            row[f'diff_vs_alpha_only_{key}'] = ours[key] - ablation[key]
        for key in ('goal_a_success_rate', 'wumpus_collision_rate'):
            row[f'diff_{key}_ci95'] = float(np.hypot(proportion_ci(base[key], n_test),
                                                     proportion_ci(ours[key], n_test)))
            row[f'diff_vs_bc_{key}_ci95'] = float(np.hypot(proportion_ci(cloned[key], n_test),
                                                           proportion_ci(ours[key], n_test)))
        result_rows.append(row)
        print(f'delta={level / 10:.1f} | demos {len(episodes):2d}, coverage {row["coverage"]} | '
              f'best alpha={alpha:g}, beta={beta:g} | policy TV {tv:.3f}')
        for label, stats in (('BC', cloned), ('AIRL', base), (f'a={alpha0:g} b=0', ablation),
                             ('Transfer', ours)):
            print(f'   {label:<9} goal {stats["goal_a_success_rate"]:6.1%}  '
                  f'wumpus {stats["wumpus_collision_rate"]:6.1%}  '
                  f'steps {stats["mean_episode_length"]:5.1f}  '
                  f'steps-to-goal {stats["mean_steps_to_goal"]:5.1f}  return {stats["mean_return"]:+.3f}')

    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('hyperparameter_search.csv', grid_rows), ('comparison.csv', result_rows)):
        with (args.output / name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'\nSaved results in: {args.output.resolve()}')


if __name__ == '__main__':
    main()
