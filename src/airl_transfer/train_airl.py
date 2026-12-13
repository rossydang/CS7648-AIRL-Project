"""Tabular Adversarial Inverse Reinforcement Learning for the Wumpus world.

Run:
    python scripts/train_airl.py --grid-size 5 --iterations 150
    python scripts/train_airl.py --grid-size 5 --data-root /path/to/your/data
    python scripts/train_airl.py --world bridge

Uses ONLY source expert demonstrations, the public source dynamics T_A, and
terminal-state locations for training. Does not train on environment rewards.
The simulator's rewards are used solely to score evaluation rollouts.

AIRL discriminator:
    f(s,a,s') = g(s,a) + gamma * (1-done) * h(s') - h(s)
    D(s,a,s') = exp(f) / (exp(f) + pi(a|s))

The generator performs exact entropy-regularized soft value iteration using
learned g and T_A (equivalent to maximizing shaped f in this tabular setting
with terminal potentials fixed at zero). Invalid wall actions are masked.
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from airl_transfer.collect import DATA_ROOT, load_trajectories
from airl_transfer.paths import REPO_ROOT
from airl_transfer.environment import GridWorld, DEFAULT_DYNAMICS_SEED, ACTIONS
from airl_transfer.worlds import CLASSIC, WORLD_NAMES, airl_model_dir, data_world_name, default_grid_size, default_max_steps


def soft_value_iteration(T, rewards, action_mask, terminal_mask, gamma=0.95,
                         temperature=0.4, tolerance=1e-9, max_iterations=2000):
    """Solve max_pi E[sum gamma^t (g(s,a) + temperature * H(pi(.|s)))].

    Terminal states have V=0 and are never acted from. Invalid actions get
    Q=-inf and pi=0. Rewards on actions leaving nonterminal states are g(s,a).
    """
    if temperature <= 0 or not 0 <= gamma < 1:
        raise ValueError('Require temperature > 0 and gamma in [0,1)')
    ns, na = action_mask.shape
    valid = action_mask & ~terminal_mask[:, None]
    V = np.zeros(ns, dtype=float)
    for _ in range(max_iterations):
        q = rewards + gamma * np.einsum('san,n->sa', T, V)
        scaled = np.where(valid, q / temperature, -np.inf)
        max_scaled = np.max(scaled, axis=1, keepdims=True)
        max_scaled[terminal_mask] = 0.0
        exp_q = np.where(valid, np.exp(np.clip(scaled - max_scaled, -700, 0)), 0.0)
        V_new = temperature * (max_scaled[:, 0] + np.log(np.maximum(exp_q.sum(axis=1), 1e-300)))
        V_new[terminal_mask] = 0.0
        if np.max(np.abs(V_new - V)) < tolerance:
            V = V_new
            break
        V = V_new
    q = rewards + gamma * np.einsum('san,n->sa', T, V)
    q[~valid] = -np.inf
    scaled = np.where(valid, q / temperature, -np.inf)
    m = np.max(scaled, axis=1, keepdims=True)
    m[terminal_mask] = 0.0
    weights = np.where(valid, np.exp(np.clip(scaled - m, -700, 0)), 0.0)
    denom = weights.sum(axis=1, keepdims=True)
    policy = np.divide(weights, denom, out=np.zeros_like(weights), where=denom > 0)
    return V, q, policy


def terminal_states(world):
    ids = world.hazard_ids + [world.to_id(world.goal)]
    mask = np.zeros(world.size ** 2, dtype=bool)
    mask[ids] = True
    return mask


def check_expert(episodes, world):
    """Catch mismatches before using saved demonstrations."""
    if not episodes:
        raise ValueError('No compatible source demonstrations found. Check data path and dynamics version/seed.')
    terminal = terminal_states(world)
    ntransitions = 0
    for i, ep in enumerate(episodes):
        for j, (s, a, sn, r, done) in enumerate(ep):
            s, a, sn = int(s), int(a), int(sn)
            if not (0 <= s < world.size ** 2 and 0 <= sn < world.size ** 2):
                raise ValueError(f'Episode {i} transition {j}: state ID out of range')
            if terminal[s] or not world.is_valid_action(s, a):
                raise ValueError(f'Episode {i} transition {j}: illegal action or post-terminal step')
            if world.transition_probabilities(s, a).get(sn, 0.0) <= 0:
                raise ValueError(f'Episode {i} transition {j}: transition impossible under source model')
            if bool(done) != bool(terminal[sn]):
                raise ValueError(f'Episode {i} transition {j}: inconsistent terminal flag')
            if done and j != len(ep) - 1:
                raise ValueError(f'Episode {i}: contains steps after terminal')
            ntransitions += 1
    if ntransitions == 0:
        raise ValueError('No transitions in compatible source episodes')
    return ntransitions


def transitions_array(episodes):
    return np.asarray([tuple(step)[:3] + (int(bool(step[4])),)
                       for ep in episodes for step in ep], dtype=np.int64)


def collect_policy_rollouts(world, policy, episode_count, max_steps, rng):
    """Generate on-policy negative samples; returns (s,a,s_next,done)."""
    samples = []
    rewards, goals, wumpus, lengths = [], 0, 0, []
    for _ in range(episode_count):
        world.reset()
        total = 0.0
        for t in range(max_steps):
            s = int(world.state)
            a = int(rng.choice(4, p=policy[s]))
            sn, r, done = world.step(a)
            samples.append((s, a, int(sn), int(done)))
            total += float(r)
            if done:
                if world.to_cell(sn) == world.goal:
                    goals += 1
                elif world.to_cell(sn) in world.hazards:
                    wumpus += 1
                break
        rewards.append(total)
        lengths.append(t + 1)
    return np.asarray(samples, dtype=np.int64), {
        'goal_rate': goals / episode_count,
        'wumpus_rate': wumpus / episode_count,
        'timeout_rate': 1.0 - (goals + wumpus) / episode_count,
        'avg_length': float(np.mean(lengths)),
        'avg_return': float(np.mean(rewards)),
    }


def train_discriminator(g, h, expert, generated, policy, gamma, learning_rate,
                        updates, batch_size, regularization, rng, terminal):
    """Balanced logistic ascent for AIRL f-log(pi) logits; tabular gradients."""
    epsilon = 1e-10
    losses = []
    h[terminal] = 0.0
    for _ in range(updates):
        n = batch_size // 2
        e_idx = rng.integers(0, len(expert), size=n)
        p_idx = rng.integers(0, len(generated), size=n)
        samples = np.concatenate((expert[e_idx], generated[p_idx]), axis=0)
        y = np.concatenate((np.ones(n), np.zeros(n)))
        s, a, sn, done = (samples[:, j] for j in range(4))
        logpi = np.log(np.maximum(policy[s, a], epsilon))
        f = g[s, a] + gamma * (1 - done) * h[sn] - h[s]
        logits = np.clip(f - logpi, -50, 50)
        pred = 1.0 / (1.0 + np.exp(-logits))
        # Maximize y*log(D)+(1-y)*log(1-D)
        error = np.clip(y - pred, -1, 1) / len(samples)
        grad_g = np.zeros_like(g)
        grad_h = np.zeros_like(h)
        np.add.at(grad_g, (s, a), error)
        np.add.at(grad_h, s, -error)
        np.add.at(grad_h, sn, error * gamma * (1 - done))
        grad_h[terminal] = 0
        g += learning_rate * (grad_g - regularization * g)
        h += learning_rate * (grad_h - regularization * h)
        h[terminal] = 0
        np.clip(g, -12, 12, out=g)
        np.clip(h, -12, 12, out=h)
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        losses.append(float(loss))
    return float(np.mean(losses))


def write_results(output, world, reward, potential, Q, V, policy, history, config, stats):
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'airl_model.npz',
                        reward=reward, potential=potential, Q=Q, V=V,
                        policy=policy, action_mask=world.action_mask(),
                        transition_matrix=world.transition_tensor())
    greedy = [int(np.argmax(policy[s])) if policy[s].sum() else None
              for s in range(world.size ** 2)]
    layout = ({'wumpus': list(world.wumpus)} if world.scenario == CLASSIC else
              {'world': data_world_name(world.scenario, 'source'),
               'hazards': [list(c) for c in world.hazards]})
    info = {'algorithm': 'tabular AIRL (discriminator + entropy-regularized soft VI)',
            'grid_size': world.size, 'task': 'source', 'goal_a': list(world.goal_a),
            **layout,
            'dynamics_version': world.dynamics_version, 'dynamics_seed': world.dynamics_seed,
            'action_encoding': {str(a): name for a, name in enumerate(ACTIONS)},
            'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(config).items()}, 'stats': stats,
            'greedy_actions': greedy, 'action_probabilities': policy.tolist(),
            'reward': reward.tolist(), 'potential': potential.tolist(),
            'Q': [[None if not np.isfinite(v) else float(v) for v in row] for row in Q],
            'V': V.tolist()}
    (output / 'airl_policy.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    with (output / 'training_history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def format_policy_grid(world, policy):
    """Readable source-policy arrows; terminal cells are labelled explicitly."""
    arrows = ('↑', '→', '↓', '←')
    result = []
    for r in range(world.size):
        row = []
        for c in range(world.size):
            s = world.to_id((r, c))
            if (r, c) == world.goal:
                token = 'A'
            elif (r, c) in world.hazards:
                token = 'W'
            else:
                token = arrows[int(np.argmax(policy[s]))]
            row.append(token)
        result.append('  '.join(row))
    return '\n'.join(result)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', default=CLASSIC, choices=WORLD_NAMES)
    parser.add_argument('--grid-size', type=int, default=None, choices=(3, 5, 7, 9),
                        help='Classic world only (default 5); other worlds have a fixed size')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--dynamics-seed', type=int, default=DEFAULT_DYNAMICS_SEED)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--iterations', type=int, default=150)
    parser.add_argument('--disc-updates', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--rollouts', type=int, default=55)
    parser.add_argument('--max-steps', type=int, default=None,
                        help='Default: 60 for the classic world, 100 for the other worlds')
    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--temperature', type=float, default=0.25)
    parser.add_argument('--learning-rate', type=float, default=0.6)
    parser.add_argument('--l2', type=float, default=0.001)
    parser.add_argument('--policy-step', type=float, default=0.5,
                        help='Blend factor toward soft-VI generator (0,1]')
    parser.add_argument('--eval-rollouts', type=int, default=200)
    return parser


def resolve_args(parser, args):
    try:
        args.grid_size = default_grid_size(args.world, args.grid_size)
    except ValueError as e:
        parser.error(str(e))
    if args.max_steps is None:
        args.max_steps = default_max_steps(args.world)
    if args.iterations < 1 or args.disc_updates < 1 or args.rollouts < 1 or args.max_steps < 1:
        parser.error('iterations, disc-updates, rollouts, max-steps must all be positive')
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error('batch-size must be even and >=2')
    if not 0 < args.policy_step <= 1:
        parser.error('policy-step must be in (0,1]')
    if args.eval_rollouts < 1:
        parser.error('eval-rollouts must be positive')
    return args


def train(args, episodes, log=print):
    """Train AIRL on source `episodes`. Returns world, arrays, history and metrics."""
    rng = np.random.default_rng(args.seed)
    world = GridWorld(size=args.grid_size, task='source', dynamics_seed=args.dynamics_seed,
                      seed=args.seed + 1, scenario=args.world)
    count = check_expert(episodes, world)
    expert = transitions_array(episodes)
    log(f'Loaded {len(episodes)} source episodes, {count} transitions from {args.data_root}')
    T = world.transition_tensor()
    valid = world.action_mask()
    terminal = terminal_states(world)
    ns = args.grid_size ** 2
    g = np.zeros((ns, 4), dtype=float)
    h = np.zeros(ns, dtype=float)
    generator = np.where(valid & ~terminal[:, None], 1.0, 0.0)
    generator /= np.maximum(generator.sum(axis=1, keepdims=True), 1.0)
    history = []
    for iteration in range(1, args.iterations + 1):
        generated, train_stats = collect_policy_rollouts(world, generator,
                                                         args.rollouts, args.max_steps, rng)
        loss = train_discriminator(g, h, expert, generated, generator, args.gamma,
                                   args.learning_rate, args.disc_updates,
                                   args.batch_size, args.l2, rng, terminal)
        _, _, improved = soft_value_iteration(T, g, valid, terminal,
                                               gamma=args.gamma, temperature=args.temperature)
        generator = (1 - args.policy_step) * generator + args.policy_step * improved
        generator[~valid | terminal[:, None]] = 0
        generator /= np.maximum(generator.sum(axis=1, keepdims=True), 1.0)
        row = {'iteration': iteration, 'discriminator_loss': loss, **train_stats}
        history.append(row)
        if iteration == 1 or iteration % 10 == 0 or iteration == args.iterations:
            log(f'iter {iteration:4d} | D loss {loss:.3f} | '
                f'generator goal {train_stats["goal_rate"]:.1%} | '
                f'Wumpus {train_stats["wumpus_rate"]:.1%}')
    V, Q, policy = soft_value_iteration(T, g, valid, terminal,
                                         gamma=args.gamma, temperature=args.temperature)
    # Evaluation uses independent gameplay RNG; no environment rewards are used in training.
    eval_world = GridWorld(size=args.grid_size, task='source', dynamics_seed=args.dynamics_seed,
                           seed=args.seed + 99, scenario=args.world)
    _, metrics = collect_policy_rollouts(eval_world, policy,
                                         args.eval_rollouts, args.max_steps,
                                         np.random.default_rng(args.seed + 100))
    log('Evaluation: ' + json.dumps(metrics, indent=2))
    log('Greedy source policy (A=goal, W=hazard):\n' + format_policy_grid(world, policy))
    stats = {'expert_episodes': len(episodes), 'expert_transitions': count,
             'evaluation': metrics, 'saved_at_utc': datetime.now(timezone.utc).isoformat()}
    return {'world': world, 'reward': g, 'potential': h, 'Q': Q, 'V': V, 'policy': policy,
            'history': history, 'stats': stats}


def main():
    parser = build_parser()
    args = resolve_args(parser, parser.parse_args())
    episodes = load_trajectories(root=args.data_root, grid_size=args.grid_size,
                                 task='source', dynamics_seed=args.dynamics_seed, world=args.world)
    result = train(args, episodes, log=lambda message: print(message, flush=True))
    output = args.output or airl_model_dir(REPO_ROOT, args.world, args.grid_size)
    write_results(output, result['world'], result['reward'], result['potential'], result['Q'],
                  result['V'], result['policy'], result['history'], args, result['stats'])
    print(f'Saved AIRL model: {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
