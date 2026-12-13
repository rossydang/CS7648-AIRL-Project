"""Scripted near-optimal demonstrator (for testing the pipeline or topping up data).

Plans with soft value iteration on the TRUE dynamics, goal and hazards of the
chosen world/task, then samples episodes and saves them in the same format as
the GUI (marked "demonstrator": "scripted"). By default it writes to
data_synthetic/ so scripted and human demonstrations never mix silently.

Examples:
    python scripts/generate_demos.py --world bridge --task source --episodes 40
    python scripts/generate_demos.py --world bridge --task target --delta-levels 0 5 10 --episodes 25
    python scripts/run_experiment.py --world bridge --data-root data_synthetic
"""
import argparse
from pathlib import Path

import numpy as np

from airl_transfer.collect import TrajectoryCollector
from airl_transfer.environment import DEFAULT_DYNAMICS_SEED, GridWorld
from airl_transfer.train_airl import soft_value_iteration, terminal_states
from airl_transfer.worlds import WORLD_NAMES, default_grid_size, default_max_steps


def expert_policy(world, temperature=0.02, gamma=0.98):
    """Boltzmann-rational policy softmax(Q*/temperature) for the world's active goal and true dynamics.

    Q* comes from (near-)hard value iteration. Soft VI at the sampling temperature would add an
    entropy bonus per step that can exceed the step penalty and make endless wandering "optimal".
    """
    T = world.transition_tensor()
    terminal = terminal_states(world)
    valid = world.action_mask()
    reward_next = np.full(world.size ** 2, world.step_penalty)
    reward_next[world.hazard_ids] = world.wumpus_penalty
    reward_next[world.to_id(world.goal)] = world.goal_reward
    rewards = T @ reward_next
    _, q, _ = soft_value_iteration(T, rewards, valid, terminal, gamma=gamma, temperature=1e-4)
    act = valid & ~terminal[:, None]
    logits = np.where(act, q / temperature, -np.inf)
    peak = np.max(logits, axis=1, keepdims=True)
    peak[~act.any(axis=1)] = 0.0
    weights = np.where(act, np.exp(logits - peak), 0.0)
    total = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)


def generate(world, episodes, root, max_steps, temperature=0.02, seed=0):
    policy = expert_policy(world, temperature)
    rng = np.random.default_rng(seed)
    collector = TrajectoryCollector(world, root=root, demonstrator='scripted')
    paths = []
    for _ in range(episodes):
        state = world.reset()
        for _ in range(max_steps):
            action = int(rng.choice(4, p=policy[state]))
            next_state, reward, done = world.step(action)
            collector.record(state, action, next_state, reward, done)
            state = next_state
            if done:
                break
        paths.append(collector.save(completed=world.done))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', required=True, choices=WORLD_NAMES)
    ap.add_argument('--task', required=True, choices=('source', 'target'))
    ap.add_argument('--delta-levels', type=int, nargs='+', default=[0], help='Target shift levels 0..10')
    ap.add_argument('--episodes', type=int, default=30, help='Episodes per delta level')
    ap.add_argument('--grid-size', type=int, default=None, help='Classic world only')
    ap.add_argument('--data-root', type=Path, default=Path('data_synthetic'))
    ap.add_argument('--temperature', type=float, default=0.02, help='Lower = more deterministic expert')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dynamics-seed', type=int, default=DEFAULT_DYNAMICS_SEED)
    args = ap.parse_args(argv)
    size = default_grid_size(args.world, args.grid_size)
    levels = [0] if args.task == 'source' else args.delta_levels
    for i, level in enumerate(levels):
        world = GridWorld(size, level, args.task, seed=args.seed + 1000 * i,
                          dynamics_seed=args.dynamics_seed, scenario=args.world)
        paths = generate(world, args.episodes, args.data_root, default_max_steps(args.world),
                         args.temperature, seed=args.seed + 1000 * i + 1)
        print(f'{args.world} {args.task} delta={level / 10:.1f}: {len(paths)} episodes -> {paths[0].parent}')


if __name__ == '__main__':
    main()
