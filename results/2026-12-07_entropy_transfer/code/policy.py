"""Frequency-based tabular behavior cloning policy from GUI demonstrations."""
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from collect import load_trajectories
from environment import ACTIONS, DEFAULT_DYNAMICS_SEED, DYNAMICS_VERSION


def behavior_clone(episodes, n_states):
    counts = np.zeros((n_states, 4), dtype=np.int64)
    for trajectory in episodes:
        for state, action, _, _, _ in trajectory:
            counts[int(state), int(action)] += 1
    totals = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
    greedy = [int(np.argmax(row)) if row.sum() else None for row in counts]
    return {'greedy_actions': greedy,
            'action_probabilities': probs.tolist(),
            'state_action_counts': counts.tolist(),
            'num_observed_states': int((totals > 0).sum()),
            'num_transitions': int(counts.sum())}


def save_bc_policy(world, data_root='data', policy_root='policies'):
    # The source model ignores delta; combine source data across levels.
    episodes = []
    if world.task == 'source':
        for level in range(11):
            episodes.extend(load_trajectories(data_root, world.size, world.task, level,
                                             dynamics_seed=world.dynamics_seed))
        delta_folder = 'delta_all'
    else:
        episodes = load_trajectories(data_root, world.size, world.task, world.delta_level,
                                     dynamics_seed=world.dynamics_seed)
        delta_folder = f'delta_{world.delta_level:02d}'
    result = behavior_clone(episodes, world.size ** 2)
    result.update({'grid_size': world.size, 'task': world.task,
                   'delta_level': world.delta_level, 'dynamics_version': DYNAMICS_VERSION,
                   'dynamics_seed': int(world.dynamics_seed),
                   'action_encoding': {str(i): a for i, a in enumerate(ACTIONS)},
                   'created_utc': datetime.now(timezone.utc).isoformat()})
    folder = Path(policy_root) / f'grid_{world.size}x{world.size}' / delta_folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{world.task}_bc_policy.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result, path
