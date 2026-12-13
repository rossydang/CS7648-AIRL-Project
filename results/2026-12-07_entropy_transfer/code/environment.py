"""Wumpus grid worlds with wall-safe, KL-calibrated transition distributions.

For legal (state, action) pairs:
  - P_A(intended direction | s,a) is uniform in [0.7, 0.9].
  - P_B_max(intended direction | s,a) is >= 0.5.
  - All directions into walls have probability exactly zero.
  - KL(P_A || P_B_max) >= MIN_ENDPOINT_KL_NATS.
  - KL(P_A || P_B_delta) = delta * KL(P_A || P_B_max).

Actions pointing INTO a wall are not legal: no distribution over valid movement
outcomes can give such an intended direction >= 50% and also block that wall.
They must be excluded from planning and human demonstration collection.
"""
from dataclasses import dataclass
import numpy as np

GRID_SIZES = (3, 5, 7, 9)
ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
DEFAULT_DYNAMICS_SEED = 2026
DYNAMICS_VERSION = 'kl_wall_safe_v4'
MIN_ENDPOINT_KL_NATS = 0.05
MAX_ENDPOINT_KL_NATS = 0.5  # avoid outliers from nearly-zero sampled probabilities


def kl_divergence(p, q):
    """Forward KL in nats, summing only positive p terms.

    Input distributions must have matching support (valid movement directions).
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float('inf')
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def _kl_calibrated_mix(source, endpoint, fraction):
    """Find a convex combination whose forward KL is fraction of endpoint KL.

    A linear convex weight does NOT generate linear KL. Monotone bisection in
    that weight gives an accurate KL-scaled interpolation without violating
    endpoint supports or intended-direction minimum probabilities.
    """
    if fraction <= 0.0:
        return source.copy()
    if fraction >= 1.0:
        return endpoint.copy()
    target_kl = fraction * kl_divergence(source, endpoint)
    lo, hi = 0.0, 1.0
    for _ in range(48):
        weight = (lo + hi) / 2.0
        mixed = (1.0 - weight) * source + weight * endpoint
        if kl_divergence(source, mixed) < target_kl:
            lo = weight
        else:
            hi = weight
    weight = (lo + hi) / 2.0
    return (1.0 - weight) * source + weight * endpoint


@dataclass
class GridWorld:
    size: int = 5
    delta_level: int = 0
    task: str = 'source'
    seed: int | None = None  # randomness for step sampling only
    dynamics_seed: int = DEFAULT_DYNAMICS_SEED
    step_penalty: float = -0.01
    goal_reward: float = 1.0
    wumpus_penalty: float = -1.0

    def __post_init__(self):
        if self.size not in GRID_SIZES:
            raise ValueError(f'size must be one of {GRID_SIZES}')
        if not 0 <= self.delta_level <= 10:
            raise ValueError('delta_level must be 0..10')
        if self.task not in ('source', 'target'):
            raise ValueError('task must be source or target')

        self.rng = np.random.default_rng(self.seed)
        n = self.size
        self.start = (n - 1, 0)
        self.goal_a = (0, n - 1)
        self.goal_b = (0, 0)
        self.wumpus = (n // 2, n // 2)  # same in both worlds, all delta levels
        self.goal = self.goal_a if self.task == 'source' else self.goal_b
        self.state = self.to_id(self.start)
        self.done = False

        # Keep source and target *endpoints* independent of delta_level and task,
        # so all trials with the same dynamics_seed share exactly the same MDPs.
        dynamics_rng = np.random.default_rng(self.dynamics_seed)
        shape = (n * n, 4, 4)  # state, commanded action, actual direction
        self._valid_action_mask = np.zeros((n * n, 4), dtype=bool)
        self._source_direction_probs = np.zeros(shape, dtype=float)
        self._endpoint_direction_probs = np.zeros(shape, dtype=float)
        self._current_direction_probs = np.zeros(shape, dtype=float)

        for s in range(n * n):
            valid = self._geometric_directions(s)
            self._valid_action_mask[s, valid] = True
            for action in valid:
                others = [direction for direction in valid if direction != action]
                intended = dynamics_rng.uniform(0.7, 0.9)
                source = self._source_direction_probs[s, action]
                source[action] = intended
                source[others] = (1.0 - intended) * dynamics_rng.dirichlet(np.ones(len(others)))

                endpoint = self._endpoint_direction_probs[s, action]
                for _ in range(128):
                    endpoint[:] = 0.0
                    endpoint[action] = dynamics_rng.uniform(0.5, 0.65)
                    endpoint[others] = ((1.0 - endpoint[action]) *
                                        dynamics_rng.dirichlet(np.ones(len(others))))
                    candidate_kl = kl_divergence(source, endpoint)
                    if MIN_ENDPOINT_KL_NATS <= candidate_kl <= MAX_ENDPOINT_KL_NATS:
                        break
                else:
                    # Guaranteed feasible: Bernoulli KL(0.7 || 0.5) > 0.08.
                    endpoint[:] = 0.0
                    endpoint[action] = 0.5
                    endpoint[others] = 0.5 * source[others] / (1.0 - intended)
                    candidate_kl = kl_divergence(source, endpoint)
                    if not MIN_ENDPOINT_KL_NATS <= candidate_kl <= MAX_ENDPOINT_KL_NATS:
                        raise RuntimeError('Could not construct KL-separated target model')

                current = _kl_calibrated_mix(source, endpoint, self.delta)
                self._current_direction_probs[s, action] = current

        self._valid_action_mask.flags.writeable = False
        self._source_direction_probs.flags.writeable = False
        self._endpoint_direction_probs.flags.writeable = False
        self._current_direction_probs.flags.writeable = False

    @property
    def delta(self):
        return self.delta_level / 10.0 if self.task == 'target' else 0.0

    def to_id(self, cell):
        row, col = cell
        return int(row) * self.size + int(col)

    def to_cell(self, state):
        return divmod(int(state), self.size)

    def _validate_state(self, state):
        state = int(state)
        if not 0 <= state < self.size * self.size:
            raise ValueError('state out of bounds')
        return state

    def _geometric_directions(self, state):
        r, c = self.to_cell(state)
        return [a for a, (dr, dc) in enumerate(DELTAS)
                if 0 <= r + dr < self.size and 0 <= c + dc < self.size]

    def valid_actions(self, state):
        return list(np.flatnonzero(self._valid_action_mask[self._validate_state(state)]))

    def action_mask(self):
        """[state, action] mask: false means action goes directly into a wall."""
        return self._valid_action_mask.copy()

    def is_valid_action(self, state, action):
        state = self._validate_state(state)
        action = int(action)
        return 0 <= action < 4 and bool(self._valid_action_mask[state, action])

    def moved(self, state, direction):
        state = self._validate_state(state)
        if not self.is_valid_action(state, direction):
            raise ValueError('Movement into a wall is not allowed')
        r, c = self.to_cell(state)
        dr, dc = DELTAS[direction]
        return self.to_id((r + dr, c + dc))

    def _check_action(self, state, action):
        state = self._validate_state(state)
        action = int(action)
        if not self.is_valid_action(state, action):
            raise ValueError(f'Action {action} at state {state} points into a wall')
        return state, action

    def direction_probabilities(self, state, action):
        """P(actual direction | s, commanded action) incl. zero wall directions."""
        s, a = self._check_action(state, action)
        return self._current_direction_probs[s, a].copy()

    def source_direction_probabilities(self, state, action):
        s, a = self._check_action(state, action)
        return self._source_direction_probs[s, a].copy()

    def endpoint_direction_probabilities(self, state, action):
        s, a = self._check_action(state, action)
        return self._endpoint_direction_probs[s, a].copy()

    def endpoint_kl_divergence(self, state, action):
        s, a = self._check_action(state, action)
        return kl_divergence(self._source_direction_probs[s, a],
                             self._endpoint_direction_probs[s, a])

    def kl_divergence(self, state, action):
        """D_KL(P_A || P_B_delta), in nats. Source effective delta = 0."""
        s, a = self._check_action(state, action)
        return kl_divergence(self._source_direction_probs[s, a],
                             self._current_direction_probs[s, a])

    def transition_probabilities(self, state, action):
        """P(next_state | s,a), with no wall moves and no boundary self-loops."""
        s, a = self._check_action(state, action)
        result = {}
        for direction in self._geometric_directions(s):
            next_state = self.moved(s, direction)
            result[next_state] = float(self._current_direction_probs[s, a, direction])
        return result

    def reset(self):
        self.state = self.to_id(self.start)
        self.done = False
        return self.state

    def reward_done(self, next_state):
        cell = self.to_cell(next_state)
        if cell == self.wumpus:
            return self.wumpus_penalty, True
        if cell == self.goal:
            return self.goal_reward, True
        return self.step_penalty, False

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode finished: reset before stepping')
        state, action = self._check_action(self.state, action)
        distribution = self.transition_probabilities(state, action)
        successors = list(distribution)
        probs = np.array([distribution[s] for s in successors], dtype=float)
        next_state = int(self.rng.choice(successors, p=probs / probs.sum()))
        reward, done = self.reward_done(next_state)
        self.state, self.done = next_state, done
        return next_state, reward, done

    def transition_tensor(self):
        """[state,action,next_state] tensor; invalid-action rows are all ZERO.

        Use action_mask() to exclude invalid actions in value iteration/AIRL.
        """
        ns = self.size * self.size
        tensor = np.zeros((ns, 4, ns), dtype=float)
        for state in range(ns):
            for action in self.valid_actions(state):
                for next_state, p in self.transition_probabilities(state, action).items():
                    tensor[state, action, next_state] = p
        return tensor
