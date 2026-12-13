"""Evaluate a learned AIRL source policy in World A and shifted World B.

Examples:
  python scripts/run_airl_policy.py --grid-size 5 --delta-level 5
  python scripts/run_airl_policy.py --grid-size 5 --all-deltas --episodes 500
  python scripts/run_airl_policy.py --grid-size 5 --delta-level 5 --render --render-episodes 3
  python scripts/run_airl_policy.py --model /path/to/airl_model.npz --greedy
  python scripts/run_airl_policy.py --world bridge --all-deltas

IMPORTANT: Both worlds use GOAL A as the terminal objective. Target World B
retains its shifted transition dynamics but Goal B is traversable. Otherwise
an evaluation in B would accidentally measure the different Goal B task.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from airl_transfer.environment import GridWorld, DEFAULT_DYNAMICS_SEED, GRID_SIZES, ACTIONS
from airl_transfer.worlds import CLASSIC, WORLD_NAMES, airl_model_dir, data_world_name, default_grid_size, default_max_steps

from airl_transfer.paths import LOCAL_RESULTS_ROOT, REPO_ROOT
SYMBOLS = ('↑', '→', '↓', '←')


def load_policy(model_path, world, greedy=False):
    if not model_path.is_file():
        raise FileNotFoundError(
            f'Cannot find trained AIRL model: {model_path}\n'
            f'First train it with: python scripts/train_airl.py --world {world.scenario}'
        )
    metadata_file = model_path.with_name('airl_policy.json')
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text(encoding='utf-8'))
        if metadata.get('grid_size') != world.size:
            raise ValueError('Trained model grid size does not match the evaluation world.')
        if metadata.get('dynamics_seed') != world.dynamics_seed:
            raise ValueError('Trained model dynamics seed differs from evaluation world.')
        if metadata.get('dynamics_version') != world.dynamics_version:
            raise ValueError('Trained model uses an incompatible dynamics version; retrain AIRL.')
        if metadata.get('world', CLASSIC) != data_world_name(world.scenario, 'source'):
            raise ValueError('Trained model was trained in a different world layout.')
    else:
        print('WARNING: airl_policy.json metadata not found. Cannot verify training dynamics seed/version.')
    with np.load(model_path, allow_pickle=False) as data:
        if 'policy' not in data.files:
            raise ValueError('Model is missing "policy" array. Supply airl_model.npz.')
        pi = np.asarray(data['policy'], dtype=float).copy()
        if 'action_mask' in data.files and not np.array_equal(data['action_mask'], world.action_mask()):
            raise ValueError('Model action mask does not match this world.')
    expected = (world.size ** 2, len(ACTIONS))
    if pi.shape != expected:
        raise ValueError(f'Model policy shape {pi.shape} does not match expected {expected}.')
    if not np.all(np.isfinite(pi)) or np.any(pi < 0):
        raise ValueError('Policy must contain finite nonnegative probabilities.')

    # Explicitly disallow invalid wall actions in BOTH domains.
    mask = world.action_mask()
    if np.any(pi[~mask] > 1e-6):
        raise ValueError('Trained policy assigns probability to actions into walls; retrain for this environment.')
    pi[~mask] = 0.0
    terminal_ids = [world.to_id(world.goal_a)] + world.hazard_ids
    for state in range(world.size ** 2):
        if state in terminal_ids:
            pi[state, :] = 0.0
            continue
        total = pi[state].sum()
        if total <= 0:
            raise ValueError(f'Nonterminal state {state} has no valid policy actions.')
        pi[state] /= total
        if greedy:
            best = int(np.argmax(pi[state]))
            pi[state] = 0.0
            pi[state, best] = 1.0
    return pi


def configure_evaluation_world(size, task, delta_level, dynamics_seed, seed, world=CLASSIC):
    world = GridWorld(size=size, task=task, delta_level=delta_level,
                      dynamics_seed=dynamics_seed, seed=seed, scenario=world)
    # Transfer evaluation: use Goal A as the goal even in target B.
    # The underlying source or target TRANSITION MODEL stays unchanged.
    world.goal = world.goal_a
    return world


def choose_action(pi, state, rng):
    return int(rng.choice(pi.shape[1], p=pi[state]))


def run_episode(world, pi, policy_rng, max_steps, on_step=None):
    state = world.reset()
    trajectory = []
    total_return = 0.0
    result = 'timeout'
    for t in range(max_steps):
        action = choose_action(pi, state, policy_rng)
        next_state, reward, done = world.step(action)
        transition = [int(state), int(action), int(next_state), float(reward), bool(done)]
        trajectory.append(transition)
        total_return += reward
        if done:
            result = ('goal_a' if world.to_cell(next_state) == world.goal_a
                      else 'wumpus' if world.to_cell(next_state) in world.hazards
                      else 'other_terminal')
        if on_step is not None:
            on_step(t + 1, action, state, next_state, reward, result if done else None)
        state = next_state
        if done:
            break
    return {
        'outcome': result,
        'steps': len(trajectory),
        'return': float(total_return),
        'transitions': trajectory,
    }


def summarize(records):
    n = len(records)
    if not n:
        raise ValueError('No evaluation episodes')
    goal_steps = [x['steps'] for x in records if x['outcome'] == 'goal_a']
    return {
        'episodes': n,
        'goal_a_success_rate': sum(x['outcome'] == 'goal_a' for x in records) / n,
        'wumpus_collision_rate': sum(x['outcome'] == 'wumpus' for x in records) / n,
        'timeout_rate': sum(x['outcome'] == 'timeout' for x in records) / n,
        'mean_episode_length': float(np.mean([x['steps'] for x in records])),
        # Successful episodes only; NaN when Goal A was never reached.
        'mean_steps_to_goal': float(np.mean(goal_steps)) if goal_steps else float('nan'),
        'std_steps_to_goal': float(np.std(goal_steps)) if goal_steps else float('nan'),
        'mean_return': float(np.mean([x['return'] for x in records])),
    }


class PygameViewer:
    """Optional lightweight real-time playback; evaluation runs without it."""
    def __init__(self, world, fps):
        try:
            import pygame
        except ImportError as e:
            raise RuntimeError('Install pygame to enable --render: pip install pygame') from e
        self.pg = pygame
        pygame.init()
        self.side = max(40, min(92, 550 // world.size))
        self.grid_pixels = self.side * world.size
        self.screen = pygame.display.set_mode((self.grid_pixels + 320, self.grid_pixels + 105))
        self.font = pygame.font.SysFont('arial', 19)
        self.small = pygame.font.SysFont('arial', 15)
        self.clock = pygame.time.Clock()
        self.fps = fps
        self.closed = False
        self.paused = False

    def draw(self, world, episode, total, step, action, outcome, pi):
        p = self.pg
        for event in p.event.get():
            if event.type == p.QUIT or (event.type == p.KEYDOWN and event.key == p.K_ESCAPE):
                self.closed = True
            if event.type == p.KEYDOWN and event.key == p.K_SPACE:
                self.paused = not self.paused
        if self.closed:
            return
        self.screen.fill((20, 29, 43))
        for state in range(world.size ** 2):
            r, c = world.to_cell(state)
            rect = p.Rect(c*self.side, r*self.side, self.side, self.side)
            p.draw.rect(self.screen, (38, 51, 68), rect)
            p.draw.rect(self.screen, (100, 115, 135), rect, width=1)
            center = rect.center
            if (r,c) == world.goal_a:
                p.draw.circle(self.screen, (85, 220, 130), center, self.side//4, 3)
                icon = 'A'
            elif (r,c) in world.hazards:
                icon = 'W'
            elif (r,c) == world.goal_b:
                icon = 'B'
            else:
                icon = SYMBOLS[int(np.argmax(pi[state]))]
            color = (239, 105, 110) if icon == 'W' else (230, 239, 248)
            label = self.font.render(icon, True, color)
            self.screen.blit(label, label.get_rect(center=center))
        ar, ac = world.to_cell(world.state)
        player = (ac*self.side + self.side//2, ar*self.side+self.side//2+self.side//3)
        p.draw.circle(self.screen, (66, 175, 255), player, max(5,self.side//10))
        x = self.grid_pixels + 18
        lines = [
            f'{world.task.upper()} | delta={world.delta:.1f}',
            f'Episode {episode}/{total}',
            f'Step {step}',
            f'Goal: A {world.goal_a}',
            f'Hazards: {len(world.hazards)}',
            'Goal B is not terminal',
            f'Action: {ACTIONS[action] if action is not None else "-"}',
            f'Result: {outcome or "in progress"}',
            'SPACE pause | ESC close',
        ]
        for i, line in enumerate(lines):
            font = self.small if i >= 8 else self.font
            self.screen.blit(font.render(line, True, (229, 237, 249)), (x, 22 + i*32))
        p.display.flip()
        self.clock.tick(self.fps)
        while self.paused and not self.closed:
            for event in p.event.get():
                if event.type == p.QUIT or (event.type == p.KEYDOWN and event.key == p.K_ESCAPE):
                    self.closed = True
                if event.type == p.KEYDOWN and event.key == p.K_SPACE:
                    self.paused = False
            self.clock.tick(30)

    def close(self):
        self.pg.quit()


def evaluate(world, policy, n_episodes, max_steps, seed, render=False, render_episodes=3, fps=8):
    policy_rng = np.random.default_rng(seed)
    viewer = PygameViewer(world, fps) if render else None
    records = []
    try:
        for i in range(n_episodes):
            if viewer and viewer.closed:
                break
            def on_step(t, a, s, sn, reward, outcome):
                if viewer is not None and i < render_episodes and not viewer.closed:
                    viewer.draw(world, i + 1, n_episodes, t, a, outcome, policy)
            result = run_episode(world, policy, policy_rng, max_steps, on_step=on_step if viewer else None)
            result.update({'episode': i + 1, 'world': world.task, 'delta': world.delta})
            records.append(result)
    finally:
        if viewer:
            viewer.close()
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default=CLASSIC, choices=WORLD_NAMES)
    ap.add_argument('--grid-size', type=int, default=None, choices=GRID_SIZES,
                    help='Classic world only (default 5)')
    ap.add_argument('--model', type=Path, default=None, help='Path to trained airl_model.npz')
    ap.add_argument('--delta-level', type=int, default=5, choices=range(11))
    ap.add_argument('--all-deltas', action='store_true', help='Test target levels 0, 1, ... 10')
    ap.add_argument('--episodes', type=int, default=200, help='Rollouts per world / delta')
    ap.add_argument('--max-steps', type=int, default=None, help='Default: 60 classic, 100 other worlds')
    ap.add_argument('--seed', type=int, default=42, help='Evaluation RNG seed')
    ap.add_argument('--dynamics-seed', type=int, default=DEFAULT_DYNAMICS_SEED)
    ap.add_argument('--greedy', action='store_true', help='Always select highest-probability action')
    ap.add_argument('--render', action='store_true', help='Display episode rollouts in a Pygame window')
    ap.add_argument('--render-episodes', type=int, default=3, help='Show first N episodes of each setting')
    ap.add_argument('--fps', type=int, default=8)
    ap.add_argument('--output', type=Path, default=LOCAL_RESULTS_ROOT / 'rollouts')
    args = ap.parse_args()
    try:
        args.grid_size = default_grid_size(args.world, args.grid_size)
    except ValueError as e:
        ap.error(str(e))
    if args.max_steps is None:
        args.max_steps = default_max_steps(args.world)
    if args.episodes < 1 or args.max_steps < 1 or args.render_episodes < 0 or args.fps < 1:
        ap.error('episodes, max-steps, fps must be positive and render-episodes nonnegative')

    model_file = args.model or (airl_model_dir(REPO_ROOT, args.world, args.grid_size) / 'airl_model.npz')
    source = configure_evaluation_world(args.grid_size, 'source', 0, args.dynamics_seed, args.seed,
                                        world=args.world)
    policy = load_policy(model_file, source, greedy=args.greedy)
    print(f'Loaded AIRL policy: {model_file.resolve()}')
    print(f'World: {args.world}; Goal A: {source.goal_a}; hazards: {list(source.hazards)}')
    print('Target world uses Goal A as the terminal goal (Goal B is not terminal).')
    print('Action selection:', 'greedy' if args.greedy else 'sample from policy')
    data = []
    summary_rows = []
    settings = [('source', 0)] + [('target', delta) for delta in
                                  (range(11) if args.all_deltas else [args.delta_level])]
    for task, level in settings:
        world = configure_evaluation_world(args.grid_size, task, level, args.dynamics_seed,
                                           seed=args.seed + 1, world=args.world)
        rollouts = evaluate(world, policy, args.episodes, args.max_steps, seed=args.seed+2,
                            render=args.render, render_episodes=args.render_episodes, fps=args.fps)
        stats = summarize(rollouts)
        summary_rows.append({'world': task, 'delta_level': level, 'delta': level/10, **stats})
        data.extend(rollouts)
        print(f'{task.upper():6} delta={level/10:.1f} | '
              f'Goal A {stats["goal_a_success_rate"]:6.1%} | '
              f'Wumpus {stats["wumpus_collision_rate"]:6.1%} | '
              f'Timeout {stats["timeout_rate"]:6.1%} | '
              f'Avg steps {stats["mean_episode_length"]:5.1f}')

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'rollout_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.output / 'episode_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['world','delta','episode','outcome','steps','return'])
        writer.writeheader()
        writer.writerows({k: ep[k] for k in writer.fieldnames} for ep in data)
    (args.output / 'sample_trajectories.json').write_text(
        json.dumps(data[:min(10, len(data))], indent=2), encoding='utf-8')
    print('Saved summary, episode results, and sample trajectories in:', args.output.resolve())


if __name__ == '__main__':
    main()
