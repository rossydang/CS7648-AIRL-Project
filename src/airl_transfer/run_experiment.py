"""One-command transfer experiment for any world layout.

    python scripts/run_experiment.py --world bridge
    python scripts/run_experiment.py --world patchy_ice_near --delta-levels 5 10
    python scripts/run_experiment.py --world wumpus                      # original 5x5 world
    python scripts/run_experiment.py --world bridge --data-root data_synthetic --quick   # smoke test

Pipeline (everything is written to --output, default local_results/experiments/<world>/<timestamp>/):
  1. Load source demos (Goal A, World A) and train tabular AIRL on them
     (or reuse a trained model with --reuse-airl).
  2. For every shift level delta with target demos (Goal B, World B):
     estimate T_B_hat and the uncertainty U_B from those demos, then build
     and evaluate the methods below on the transfer task (Goal A in World B:
     B dynamics, B hazards, B start states; Goal B is not terminal).
  3. Tune every method with free parameters on --tune-seed rollouts,
     select by mean return, and re-test the selection on fresh --test-seed rollouts.
  4. Save CSVs, arrays, a copy of the input demos, plots and report.md.

Methods
  bc                  frequency behaviour cloning of source demos (uniform in unvisited states)
  airl                stored AIRL policy, softmax(Q_A / temperature)
  airl_greedy         argmax_a Q_A
  alpha_only          softmax(alpha Q_A), alpha tuned               (ablation: no uncertainty)
  proposed            softmax(alpha Q_A - beta U_B_hat)             (the proposal)
  count_penalty       softmax(alpha Q_A - beta / sqrt(1 + N_B))     (diagnostic: "was it demonstrated?")
  value_shift         softmax(alpha Q_A - beta D),  D = E_{T_A_hat}[W_A] - E_{T_B_hat}[W_A]
                      (W_A = V_A with goal = max V_A, hazards = min V_A; value lost by the dynamics change)
  pessimistic_replan  soft VI under T_B_hat with reward g_A - (beta/alpha) U_B_hat, temperature 1/alpha
  oracle_entropy      softmax(alpha Q_A - beta U_B_true)            (privileged: true B entropy)
  oracle_replan       optimal policy for true T_B, B hazards and TRUE reward, gamma 0.99 (privileged upper reference)
"""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from airl_transfer.collect import DATA_ROOT, load_trajectories
from airl_transfer.environment import ACTIONS, DEFAULT_DYNAMICS_SEED, GRID_SIZES, GridWorld
from airl_transfer.run_airl_policy import configure_evaluation_world
from airl_transfer.train_airl import (build_parser as airl_parser, resolve_args as airl_resolve, soft_value_iteration,
                        terminal_states, train as train_airl, write_results)
from airl_transfer.transfer_policy import (arrival_values, complete_policy, proportion_ci, source_bc_policy, target_uncertainty,
                             transfer_policy, value_shift)
from airl_transfer.worlds import CLASSIC, WORLD_NAMES, default_grid_size, default_max_steps, get_scenario

from airl_transfer.paths import LOCAL_RESULTS_ROOT, REPO_ROOT
METHODS = ('bc', 'airl', 'airl_greedy', 'alpha_only', 'proposed', 'value_shift', 'count_penalty',
           'pessimistic_replan', 'oracle_entropy', 'oracle_replan')
PRIVILEGED = {'oracle_entropy', 'oracle_replan'}
ORACLE_GAMMA = 0.99
ORACLE_TEMPERATURE = 1e-3
METRICS = ('goal_a_success_rate', 'hazard_rate', 'timeout_rate', 'mean_episode_length',
           'mean_steps_to_goal', 'std_steps_to_goal', 'mean_return', 'return_se')


class Logger:
    def __init__(self, path):
        self.file = path.open('w', encoding='utf-8')

    def __call__(self, message=''):
        print(message, flush=True)
        self.file.write(str(message) + '\n')
        self.file.flush()


# ----------------------------------------------------------------------------- evaluation
class BatchEvaluator:
    """Vectorised rollouts of a fixed policy in one world (all episodes in parallel)."""

    def __init__(self, world, max_steps):
        n = world.size ** 2
        self.world, self.n, self.max_steps = world, n, max_steps
        T = world.transition_tensor()
        totals = T.sum(axis=2, keepdims=True)
        self.T_cum = np.cumsum(np.divide(T, totals, out=np.zeros_like(T), where=totals > 0), axis=2)
        self.goal = world.to_id(world.goal)
        self.hazard = np.zeros(n, dtype=bool)
        self.hazard[world.hazard_ids] = True
        self.terminal = self.hazard.copy()
        self.terminal[self.goal] = True
        self.reward = np.full(n, world.step_penalty)
        self.reward[self.hazard] = world.wumpus_penalty
        self.reward[self.goal] = world.goal_reward
        self.starts = np.array([world.to_id(c) for c in world.starts])

    def run(self, policy, episodes, seed):
        rng = np.random.default_rng(seed)
        policy = complete_policy(policy, self.world)
        totals = policy.sum(axis=1, keepdims=True)
        cum = np.cumsum(np.divide(policy, totals, out=np.zeros_like(policy), where=totals > 0), axis=1)
        cum[:, -1] = np.where(totals[:, 0] > 0, 1.0, 0.0)
        state = self.starts[rng.integers(len(self.starts), size=episodes)]
        start = state.copy()
        alive = np.ones(episodes, dtype=bool)
        steps = np.zeros(episodes, dtype=np.int64)
        ret = np.zeros(episodes)
        end = np.full(episodes, -1)
        visits = np.zeros(self.n, dtype=np.int64)
        sa_visits = np.zeros((self.n, 4), dtype=np.int64)
        for _ in range(self.max_steps):
            idx = np.flatnonzero(alive)
            if not idx.size:
                break
            s = state[idx]
            np.add.at(visits, s, 1)
            a = np.argmax(cum[s] > rng.random(idx.size)[:, None], axis=1)
            np.add.at(sa_visits, (s, a), 1)
            sn = np.argmax(self.T_cum[s, a] > rng.random(idx.size)[:, None], axis=1)
            ret[idx] += self.reward[sn]
            steps[idx] += 1
            state[idx] = sn
            done = self.terminal[sn]
            end[idx[done]] = sn[done]
            alive[idx[done]] = False
        terminal_hits = np.bincount(end[end >= 0], minlength=self.n)
        outcome = np.where(end == self.goal, 'goal_a', np.where(end >= 0, 'hazard', 'timeout'))
        return {'outcome': outcome, 'steps': steps, 'return': ret, 'start': start, 'end_state': end,
                'visits': visits, 'sa_visits': sa_visits, 'terminal_hits': terminal_hits}


def summarize(run):
    out, steps, ret = run['outcome'], run['steps'], run['return']
    goal = out == 'goal_a'
    return {
        'episodes': int(out.size),
        'goal_a_success_rate': float(goal.mean()),
        'hazard_rate': float((out == 'hazard').mean()),
        'timeout_rate': float((out == 'timeout').mean()),
        'mean_episode_length': float(steps.mean()),
        'mean_steps_to_goal': float(steps[goal].mean()) if goal.any() else float('nan'),
        'std_steps_to_goal': float(steps[goal].std()) if goal.any() else float('nan'),
        'mean_return': float(ret.mean()),
        'return_se': float(ret.std(ddof=1) / np.sqrt(ret.size)) if ret.size > 1 else float('nan'),
    }


# ----------------------------------------------------------------------------- policies
def greedy_policy(Q, valid, terminal):
    act = valid & ~terminal[:, None] & np.isfinite(Q)
    policy = np.zeros(Q.shape)
    for s in np.flatnonzero(act.any(axis=1)):
        policy[s, np.argmax(np.where(act[s], Q[s], -np.inf))] = 1.0
    return policy


def true_entropy(world):
    T = world.transition_tensor()
    logT = np.log(np.where(T > 0, T, 1.0))
    return -(T * logT).sum(axis=2)


def true_rewards(world):
    """Expected environment reward r(s,a) = sum_s' T(s,a,s') r(s') for the world's goal and hazards."""
    T = world.transition_tensor()
    r_next = np.full(world.size ** 2, world.step_penalty)
    r_next[world.hazard_ids] = world.wumpus_penalty
    r_next[world.to_id(world.goal)] = world.goal_reward
    return T @ r_next


def observed_hazards(episodes, world):
    """Cells where a target demo ended on a terminal that is not Goal B."""
    cells = set()
    for ep in episodes:
        s, a, sn, r, done = ep[-1]
        if done and world.to_cell(sn) != world.goal_b:
            cells.add(int(sn))
    return sorted(cells)


def build_methods(ctx, level_ctx, args):
    """Return {method: (param_grid, builder(alpha, beta) -> policy)}."""
    Q, g, valid, term_a = ctx['Q'], ctx['reward'], ctx['valid'], ctx['terminal_a']
    U_hat, U_true, U_cnt = level_ctx['U_hat'], level_ctx['U_true'], level_ctx['U_count']
    alphas, betas = args.alphas, sorted(set(args.betas) | {0.0})
    grid2 = [(a, b) for a in alphas for b in betas]
    gamma = ctx['gamma']

    plan_terminal = term_a.copy()
    plan_terminal[level_ctx['observed_hazards']] = True
    true_terminal = level_ctx['terminal_b']

    def replan(T, terminal, penalty, alpha):
        _, _, policy = soft_value_iteration(T, g - penalty, valid, terminal, gamma=gamma, temperature=1.0 / alpha)
        return policy

    def oracle():
        # Near-hard VI: a soft temperature would add an entropy bonus that outweighs the +1 goal at gamma 0.99.
        _, _, policy = soft_value_iteration(level_ctx['T_true'], level_ctx['R_true'], valid, true_terminal,
                                            gamma=ORACLE_GAMMA, temperature=ORACLE_TEMPERATURE)
        return policy

    return {
        'bc': ([(None, None)], lambda a, b: ctx['bc']),
        'airl': ([(ctx['alpha_airl'], 0.0)], lambda a, b: transfer_policy(Q, U_hat, valid, term_a, a, 0.0)),
        'airl_greedy': ([(None, None)], lambda a, b: greedy_policy(Q, valid, term_a)),
        'alpha_only': ([(a, 0.0) for a in alphas], lambda a, b: transfer_policy(Q, U_hat, valid, term_a, a, 0.0)),
        'proposed': (grid2, lambda a, b: transfer_policy(Q, U_hat, valid, term_a, a, b)),
        'value_shift': (grid2, lambda a, b: transfer_policy(Q, level_ctx['D'], valid, term_a, a, b)),
        'count_penalty': (grid2, lambda a, b: transfer_policy(Q, U_cnt, valid, term_a, a, b)),
        'pessimistic_replan': (grid2, lambda a, b: replan(level_ctx['T_hat'], plan_terminal, (b / a) * U_hat, a)),
        'oracle_entropy': (grid2, lambda a, b: transfer_policy(Q, U_true, valid, term_a, a, b)),
        'oracle_replan': ([(None, None)], lambda a, b: oracle()),
    }


# ----------------------------------------------------------------------------- io helpers
def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_info():
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ''
    return {'commit': run('git', 'rev-parse', 'HEAD'), 'status_short': run('git', 'status', '--short')}


def demo_stats(episodes, world, label, level):
    n = len(episodes)
    ends = [ep[-1] for ep in episodes if ep]
    goal = sum(1 for e in ends if e[4] and world.to_cell(e[2]) == world.goal)
    hazard = sum(1 for e in ends if e[4] and world.to_cell(e[2]) in world.hazards)
    covered = set((int(s), int(a)) for ep in episodes for s, a, *_ in ep)
    return {'demos': label, 'delta_level': level, 'episodes': n,
            'transitions': sum(len(ep) for ep in episodes),
            'goal_reached': goal, 'hazard_hit': hazard, 'unfinished': n - goal - hazard,
            'mean_length': float(np.mean([len(ep) for ep in episodes])) if n else float('nan'),
            'state_action_coverage': len(covered), 'legal_state_actions': int(world.action_mask().sum())}


def snapshot_inputs(out, paths, data_root):
    """Copy demo files keeping their layout, so `--data-root <out>/inputs/data` reproduces the run."""
    data_dir = out / 'inputs' / 'data'
    root = Path(data_root).resolve()
    manifest = []
    for p in paths:
        p = Path(p).resolve()
        dest = data_dir / p.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        manifest.append({'file': str(dest.relative_to(out)), 'original': str(p), 'sha256': sha256(p)})
    write_csv(out / 'inputs' / 'manifest.csv', manifest)
    return len(manifest)


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', required=True, choices=WORLD_NAMES)
    ap.add_argument('--grid-size', type=int, default=None, choices=GRID_SIZES, help='Classic world only')
    ap.add_argument('--data-root', type=Path, default=DATA_ROOT)
    ap.add_argument('--output', type=Path, default=None,
                    help='Default: local_results/experiments/<world>/<UTC timestamp>')
    ap.add_argument('--delta-levels', type=int, nargs='*', default=None, help='Default: every level with target demos')
    ap.add_argument('--dynamics-seed', type=int, default=DEFAULT_DYNAMICS_SEED)
    ap.add_argument('--reuse-airl', type=Path, default=None, help='Folder with airl_model.npz + airl_policy.json')
    ap.add_argument('--airl-iterations', type=int, default=150)
    ap.add_argument('--airl-seed', type=int, default=42)
    ap.add_argument('--airl-temperature', type=float, default=0.25)
    ap.add_argument('--alphas', type=float, nargs='+', default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument('--betas', type=float, nargs='+', default=[0, 0.5, 1, 2, 4, 8, 16, 32])
    ap.add_argument('--prior', type=float, default=1.0, help='Dirichlet pseudo-count for T_B_hat')
    ap.add_argument('--tune-episodes', type=int, default=1000)
    ap.add_argument('--test-episodes', type=int, default=4000)
    ap.add_argument('--tune-seed', type=int, default=1000)
    ap.add_argument('--test-seed', type=int, default=5000)
    ap.add_argument('--max-steps', type=int, default=None, help='Default: 60 classic, 100 other worlds')
    ap.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--no-copy-data', action='store_true', help='Do not copy demo files into the output')
    ap.add_argument('--quick', action='store_true',
                    help='Smoke test: 20 AIRL iterations, 200 tune / 400 test episodes, smaller grids')
    args = ap.parse_args(argv)
    if args.quick:  # quick only changes defaults; explicitly passed values still win
        ap.set_defaults(airl_iterations=20, tune_episodes=200, test_episodes=400, alphas=[2, 8, 32], betas=[0, 2, 8])
        args = ap.parse_args(argv)
    try:
        args.grid_size = default_grid_size(args.world, args.grid_size)
    except ValueError as e:
        ap.error(str(e))
    if args.max_steps is None:
        args.max_steps = default_max_steps(args.world)
    if min(args.tune_episodes, args.test_episodes, args.max_steps, args.airl_iterations) < 1:
        ap.error('episode counts, max-steps and airl-iterations must be positive')
    if min(args.alphas) <= 0 or min(args.betas) < 0:
        ap.error('alphas must be > 0 and betas >= 0')
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        args.output = LOCAL_RESULTS_ROOT / 'experiments' / args.world / stamp
    return args


def load_or_train_airl(args, source_episodes, out, log):
    airl_dir = out / 'airl'
    if args.reuse_airl:
        src = Path(args.reuse_airl)
        meta = json.loads((src / 'airl_policy.json').read_text(encoding='utf-8'))
        source = GridWorld(args.grid_size, 0, 'source', dynamics_seed=args.dynamics_seed, scenario=args.world)
        if meta.get('grid_size') != args.grid_size or meta.get('dynamics_version') != source.dynamics_version:
            raise SystemExit('--reuse-airl model does not match this world')
        if meta.get('world', CLASSIC) != (args.world if args.world == CLASSIC else source.spec.data_source_name):
            raise SystemExit('--reuse-airl model was trained in a different world')
        airl_dir.mkdir(parents=True, exist_ok=True)
        for name in ('airl_model.npz', 'airl_policy.json', 'training_history.csv'):
            if (src / name).exists():
                shutil.copy2(src / name, airl_dir / name)
        log(f'Reusing AIRL model from {src}')
    else:
        parser = airl_parser()
        airl_args = parser.parse_args(['--world', args.world, '--data-root', str(args.data_root),
                                       '--dynamics-seed', str(args.dynamics_seed), '--seed', str(args.airl_seed),
                                       '--iterations', str(args.airl_iterations),
                                       '--temperature', str(args.airl_temperature),
                                       '--max-steps', str(args.max_steps)]
                                      + (['--grid-size', str(args.grid_size)] if args.world == CLASSIC else []))
        airl_args = airl_resolve(parser, airl_args)
        airl_args.output = airl_dir
        log(f'Training AIRL ({args.airl_iterations} iterations) on source demos ...')
        result = train_airl(airl_args, source_episodes, log=log)
        write_results(airl_dir, result['world'], result['reward'], result['potential'], result['Q'],
                      result['V'], result['policy'], result['history'], airl_args, result['stats'])
    with np.load(airl_dir / 'airl_model.npz', allow_pickle=False) as data:
        model = {k: np.asarray(data[k]) for k in data.files}
    meta = json.loads((airl_dir / 'airl_policy.json').read_text(encoding='utf-8'))
    history = []
    if (airl_dir / 'training_history.csv').exists():
        with (airl_dir / 'training_history.csv').open(encoding='utf-8') as f:
            history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return model, meta, history


def main(argv=None):
    args = parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / 'figures').mkdir(exist_ok=True)
    log = Logger(out / 'log.txt')
    started = time.time()
    spec = get_scenario(args.world)
    log(f'World: {args.world}' + (f' - {spec.title}' if spec else ' - classic Wumpus'))
    if spec:
        log(f'Question: {spec.question}')
    log(f'Output: {out}')

    # ---------------------------------------------------------------- data
    source_episodes, source_paths = load_trajectories(args.data_root, args.grid_size, 'source',
                                                      dynamics_seed=args.dynamics_seed, world=args.world,
                                                      return_paths=True)
    if not source_episodes:
        raise SystemExit(f'No source demonstrations for world "{args.world}" in {args.data_root}.\n'
                         f'Collect them with: python scripts/gui.py  (press M to pick the world, T for SOURCE)')
    levels = args.delta_levels
    if levels is None:
        levels = [lvl for lvl in range(11)
                  if load_trajectories(args.data_root, args.grid_size, 'target', lvl,
                                       dynamics_seed=args.dynamics_seed, world=args.world)]
    if not levels:
        raise SystemExit(f'No target demonstrations for world "{args.world}" in {args.data_root}.\n'
                         f'Collect them with: python scripts/gui.py  (press M to pick the world, T for TARGET)')

    source = configure_evaluation_world(args.grid_size, 'source', 0, args.dynamics_seed, seed=0, world=args.world)
    valid = source.action_mask()
    terminal_a = terminal_states(source)
    demo_rows = [demo_stats(source_episodes, source, 'source', 0)]
    all_paths = list(source_paths)

    # ---------------------------------------------------------------- AIRL + BC
    model, meta, history = load_or_train_airl(args, source_episodes, out, log)
    temperature = float(meta['config']['temperature'])
    bc, bc_unvisited = source_bc_policy(source_episodes, valid, terminal_a)
    ctx = {'Q': model['Q'].astype(float), 'reward': model['reward'].astype(float), 'valid': valid,
           'terminal_a': terminal_a, 'bc': bc, 'alpha_airl': 1.0 / temperature,
           'gamma': float(meta['config'].get('gamma', 0.95))}
    _, ctx['T_hat_A'], ctx['counts_A'] = target_uncertainty(source_episodes, source, prior=args.prior)
    ctx['W_A'] = arrival_values(model['V'].astype(float), terminal_a, source.to_id(source.goal))
    log(f'BC: {len(source_episodes)} source episodes, {bc_unvisited} unvisited nonterminal states act uniformly')

    # Sanity reference: BC and AIRL in World A on Goal A.
    source_eval = BatchEvaluator(source, args.max_steps)
    world_a_rows = []
    for name, pi in (('bc', bc), ('airl', model['policy'].astype(float)),
                     ('airl_greedy', greedy_policy(ctx['Q'], valid, terminal_a))):
        stats = summarize(source_eval.run(pi, args.test_episodes, args.test_seed))
        world_a_rows.append({'world': 'A', 'method': name, **stats})
        log(f'World A | {name:<12} success {stats["goal_a_success_rate"]:6.1%} hazard {stats["hazard_rate"]:6.1%}')

    # ---------------------------------------------------------------- per delta
    search_rows, comparison_rows, episode_rows, uncertainty_rows = [], [], [], []
    per_level = {}
    for level in levels:
        log(f'\n=== delta = {level / 10:.1f} (level {level}) ===')
        target_world = GridWorld(args.grid_size, level, 'target', dynamics_seed=args.dynamics_seed, scenario=args.world)
        episodes, paths = load_trajectories(args.data_root, args.grid_size, 'target', level,
                                            dynamics_seed=args.dynamics_seed, world=args.world, return_paths=True)
        if not episodes:
            log('No target demos at this level; skipped.')
            continue
        all_paths += paths
        demo_rows.append(demo_stats(episodes, target_world, 'target', level))
        U_hat, T_hat, counts = target_uncertainty(episodes, target_world, prior=args.prior)
        eval_world = configure_evaluation_world(args.grid_size, 'target', level, args.dynamics_seed,
                                                seed=0, world=args.world)
        terminal_b = terminal_states(eval_world)
        level_ctx = {'U_hat': U_hat, 'T_hat': T_hat, 'counts': counts,
                     'U_true': np.where(valid, true_entropy(target_world), 0.0),
                     'U_count': np.where(valid, 1.0 / np.sqrt(1.0 + counts), 0.0),
                     'T_true': eval_world.transition_tensor(), 'R_true': true_rewards(eval_world),
                     'terminal_b': terminal_b,
                     'observed_hazards': observed_hazards(episodes, target_world),
                     'D': value_shift(ctx['T_hat_A'], T_hat, ctx['W_A'], valid)}
        coverage = int(((counts > 0) & valid).sum())
        log(f'Target demos: {len(episodes)} episodes, coverage {coverage}/{int(valid.sum())} state-actions, '
            f'hazards seen in demos: {[eval_world.to_cell(s) for s in level_ctx["observed_hazards"]]}')
        for s in range(source.size ** 2):
            for a in range(4):
                if valid[s, a]:
                    uncertainty_rows.append({'delta_level': level, 'state': s, 'row': s // source.size,
                                             'col': s % source.size, 'action': ACTIONS[a],
                                             'samples': int(counts[s, a]), 'U_hat': U_hat[s, a],
                                             'U_true': level_ctx['U_true'][s, a], 'U_count': level_ctx['U_count'][s, a],
                                             'D_value_shift': level_ctx['D'][s, a],
                                             'source_samples': int(ctx['counts_A'][s, a]),
                                             'true_slip': target_world.slip_probability(s, a)})

        evaluator = BatchEvaluator(eval_world, args.max_steps)
        methods = build_methods(ctx, level_ctx, args)
        chosen, runs, policies = {}, {}, {}
        for name in args.methods:
            grid, build = methods[name]
            best = None
            for alpha, beta in grid:
                pi = build(alpha, beta)
                if len(grid) > 1:
                    stats = summarize(evaluator.run(pi, args.tune_episodes, args.tune_seed))
                    search_rows.append({'delta_level': level, 'method': name, 'alpha': alpha, 'beta': beta, **stats})
                    score = stats['mean_return']
                else:
                    score = 0.0
                if best is None or score > best[0]:
                    best = (score, alpha, beta, pi)
            _, alpha, beta, pi = best
            run = evaluator.run(pi, args.test_episodes, args.test_seed)
            chosen[name], runs[name], policies[name] = (alpha, beta), run, pi
        base = summarize(runs['airl']) if 'airl' in runs else None
        bc_stats = summarize(runs['bc']) if 'bc' in runs else None
        airl_pi = complete_policy(model['policy'].astype(float), eval_world)
        n = args.test_episodes
        for name in args.methods:
            stats = summarize(runs[name])
            alpha, beta = chosen[name]
            tv = 0.5 * np.abs(complete_policy(policies[name], eval_world) - airl_pi).sum(axis=1)[~terminal_b].mean()
            row = {'delta_level': level, 'delta': level / 10, 'method': name,
                   'privileged': name in PRIVILEGED, 'alpha': alpha, 'beta': beta,
                   'target_demo_episodes': len(episodes), 'coverage': coverage,
                   'policy_tv_from_airl': float(tv), **stats,
                   'success_ci95': proportion_ci(stats['goal_a_success_rate'], n),
                   'hazard_ci95': proportion_ci(stats['hazard_rate'], n)}
            for ref_name, ref in (('airl', base), ('bc', bc_stats)):
                if ref is None:
                    continue
                for key in ('goal_a_success_rate', 'hazard_rate', 'mean_return'):
                    row[f'diff_vs_{ref_name}_{key}'] = stats[key] - ref[key]
                row[f'diff_vs_{ref_name}_success_ci95'] = float(np.hypot(
                    proportion_ci(stats['goal_a_success_rate'], n), proportion_ci(ref['goal_a_success_rate'], n)))
            comparison_rows.append(row)
            for i in range(n):
                run = runs[name]
                episode_rows.append({'delta_level': level, 'method': name, 'episode': i,
                                     'start_state': int(run['start'][i]), 'outcome': run['outcome'][i],
                                     'end_state': int(run['end_state'][i]), 'steps': int(run['steps'][i]),
                                     'return': round(float(run['return'][i]), 6)})
            params = '' if alpha is None else f'alpha={alpha:g} beta={beta:g}'
            log(f'  {name:<19} success {stats["goal_a_success_rate"]:6.1%}  hazard {stats["hazard_rate"]:6.1%}  '
                f'timeout {stats["timeout_rate"]:5.1%}  steps-to-goal {stats["mean_steps_to_goal"]:5.1f}  '
                f'return {stats["mean_return"]:+.3f}  {params}')

        level_dir = out / 'deltas' / f'delta_{level:02d}'
        level_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(level_dir / 'estimates.npz', U_hat=U_hat, T_hat=T_hat, counts=counts,
                            U_true=level_ctx['U_true'], U_count=level_ctx['U_count'], T_true=level_ctx['T_true'],
                            D=level_ctx['D'], T_hat_A=ctx['T_hat_A'], counts_A=ctx['counts_A'], W_A=ctx['W_A'],
                            valid=valid, terminal_b=terminal_b,
                            observed_hazards=np.array(level_ctx['observed_hazards'], dtype=int))
        np.savez_compressed(level_dir / 'policies.npz', **policies)
        np.savez_compressed(level_dir / 'rollouts.npz',
                            **{f'{m}_{k}': runs[m][k] for m in runs
                               for k in ('visits', 'sa_visits', 'terminal_hits', 'steps', 'return', 'start', 'end_state')},
                            **{f'{m}_outcome': runs[m]['outcome'].astype('U8') for m in runs})
        per_level[level] = {'world': target_world, 'eval_world': eval_world, 'episodes': episodes,
                            'ctx': level_ctx, 'runs': runs, 'policies': policies, 'chosen': chosen}

    # ---------------------------------------------------------------- save
    write_csv(out / 'comparison.csv', comparison_rows)
    write_csv(out / 'search.csv', search_rows)
    write_csv(out / 'episodes.csv', episode_rows)
    write_csv(out / 'uncertainty.csv', uncertainty_rows)
    write_csv(out / 'demonstrations.csv', demo_rows)
    write_csv(out / 'world_a_reference.csv', world_a_rows)
    copied = 0 if args.no_copy_data else snapshot_inputs(out, all_paths, args.data_root)
    config = {
        'command': ' '.join([Path(sys.executable).name] + sys.argv) if argv is None else ['run_experiment.py'] + list(argv),
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'world': spec.to_dict() if spec else {'name': CLASSIC, 'size': args.grid_size},
        'airl_config': meta.get('config'), 'airl_stats': meta.get('stats'),
        'methods_doc': __doc__.split('Methods')[1].strip(),
        'demo_files': len(all_paths), 'demo_files_copied': copied,
        'git': git_info(), 'python': platform.python_version(), 'numpy': np.__version__,
        'platform': platform.platform(), 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'runtime_seconds': round(time.time() - started, 1),
    }
    (out / 'config.json').write_text(json.dumps(config, indent=2, default=str), encoding='utf-8')

    figures = []
    if not args.no_plots:
        from airl_transfer.experiment_plots import make_all_plots
        figures = make_all_plots(out, args, source, model, history, source_episodes, per_level,
                                 comparison_rows, search_rows, log)
    from airl_transfer.experiment_report import write_report
    write_report(out, args, spec, demo_rows, world_a_rows, comparison_rows, figures, config)
    log(f'\nDone in {time.time() - started:.0f}s. Report: {out / "report.md"}')
    log.file.close()
    return out


if __name__ == '__main__':
    main()
