"""Save and load human demonstrations for BC, AIRL, and MLE."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from environment import DYNAMICS_VERSION, DEFAULT_DYNAMICS_SEED, ACTIONS, MIN_ENDPOINT_KL_NATS, MAX_ENDPOINT_KL_NATS

DATA_ROOT = Path('data')


class TrajectoryCollector:
    def __init__(self, world, root=DATA_ROOT):
        self.world = world
        self.root = Path(root)
        self.trajectory = []

    def record(self, state, action, next_state, reward, done):
        self.trajectory.append((int(state), int(action), int(next_state), float(reward), bool(done)))

    def save(self, completed=None):
        if not self.trajectory:
            return None
        w = self.world
        folder = self.root / f'grid_{w.size}x{w.size}' / f'delta_{w.delta_level:02d}' / w.task
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        path = folder / f'episode_{stamp}.json'
        terminal = self.trajectory[-1][4]
        record = {
            'schema_version': 4,
            'kl_metric': 'D_KL(T_A || T_B_delta), natural-log units (nats)',
            'kl_interpolation': 'KL(source || target_delta) = delta * KL(source || target_full)',
            'min_endpoint_kl_nats': MIN_ENDPOINT_KL_NATS,
            'max_endpoint_kl_nats': MAX_ENDPOINT_KL_NATS,
            'invalid_action_behavior': 'wall-directed actions forbidden and not logged',
            'dynamics_version': DYNAMICS_VERSION,
            'dynamics_seed': int(w.dynamics_seed),
            'grid_size': w.size,
            'delta_level': w.delta_level,
            'delta_effective': w.delta,
            'task': w.task,
            'goal': list(w.goal),
            'goal_a': list(w.goal_a),
            'goal_b': list(w.goal_b),
            'wumpus': list(w.wumpus),
            'start': list(w.start),
            'state_encoding': 'row * grid_size + col',
            'action_encoding': {str(i): name for i, name in enumerate(ACTIONS)},
            'completed': terminal if completed is None else bool(completed),
            'final_state': self.trajectory[-1][2],
            'transitions': [list(t) for t in self.trajectory],
        }
        path.write_text(json.dumps(record, indent=2), encoding='utf-8')
        self.trajectory.clear()
        return path


def load_trajectories(root=DATA_ROOT, grid_size=None, task=None, delta_level=None,
                      dynamics_version=DYNAMICS_VERSION, dynamics_seed=DEFAULT_DYNAMICS_SEED):
    """Load compatible episodes, excluding legacy dynamics by default."""
    episodes = []
    for path in sorted(Path(root).rglob('episode_*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        if grid_size is not None and data['grid_size'] != grid_size:
            continue
        if task is not None and data['task'] != task:
            continue
        if delta_level is not None and data['delta_level'] != delta_level:
            continue
        if dynamics_version is not None and data.get('dynamics_version') != dynamics_version:
            continue
        if dynamics_seed is not None and data.get('dynamics_seed') != dynamics_seed:
            continue
        episodes.append([tuple(t) for t in data['transitions']])
    return episodes


def transition_counts(episodes, n_states, n_actions=4):
    counts = np.zeros((n_states, n_actions, n_states), dtype=np.int64)
    for trajectory in episodes:
        for s, a, sn, _, _ in trajectory:
            counts[int(s), int(a), int(sn)] += 1
    return counts


def mle_transition_model(episodes, n_states, n_actions=4):
    counts = transition_counts(episodes, n_states, n_actions)
    totals = counts.sum(axis=-1, keepdims=True)
    model = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
    return model, totals[..., 0] > 0
