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

Other layouts (bridge, shifted start, patchy ice, new hazard) are selected with
GridWorld(scenario=...). They use the structured slip dynamics documented in
worlds.py; the classic 'wumpus' world above is unchanged.
"""
from dataclasses import dataclass
import numpy as np

from airl_transfer.worlds import CLASSIC, SCENARIO_DYNAMICS_VERSION, get_scenario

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
    size: int | None = None  # classic default 5; scenarios have a fixed size
    delta_level: int = 0
    task: str = 'source'
    seed: int | None = None  # randomness for step sampling only
    dynamics_seed: int = DEFAULT_DYNAMICS_SEED
    step_penalty: float = -0.01
    goal_reward: float = 1.0
    wumpus_penalty: float = -1.0  # penalty for entering any hazard cell
    scenario: str = CLASSIC

    def __post_init__(self):
        self.spec = get_scenario(self.scenario)
        if self.size is None:
            self.size = 5 if self.spec is None else self.spec.size
        if self.spec is not None and self.size != self.spec.size:
            raise ValueError(f'World "{self.scenario}" is fixed at {self.spec.size}x{self.spec.size}')
        if self.spec is None and self.size not in GRID_SIZES:
            raise ValueError(f'size must be one of {GRID_SIZES}')
        if not 0 <= self.delta_level <= 10:
            raise ValueError('delta_level must be 0..10')
        if self.task not in ('source', 'target'):
            raise ValueError('task must be source or target')

        self.rng = np.random.default_rng(self.seed)
        n = self.size
        source_task = self.task == 'source'
        if self.spec is None:
            self.starts = ((n - 1, 0),)
            self.goal_a = (0, n - 1)
            self.goal_b = (0, 0)
            self.wumpus = (n // 2, n // 2)  # same in both worlds, all delta levels
            self.hazards = (self.wumpus,)
            self.dynamics_version = DYNAMICS_VERSION
        else:
            self.starts = tuple(self.spec.starts_a if source_task else self.spec.starts_b)
            self.goal_a, self.goal_b = self.spec.goal_a, self.spec.goal_b
            self.hazards = tuple(self.spec.hazards_a if source_task else self.spec.hazards_b)
            self.dynamics_version = SCENARIO_DYNAMICS_VERSION
        self.start = self.starts[0]
        self.goal = self.goal_a if source_task else self.goal_b
        self.state = self.to_id(self.start)
        self.done = False

        if self.spec is not None:
            self._build_scenario_dynamics()
            return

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

    def _build_scenario_dynamics(self):
        n = self.size
        shape = (n * n, 4, 4)
        self._valid_action_mask = np.zeros((n * n, 4), dtype=bool)
        self._source_direction_probs = np.zeros(shape, dtype=float)
        self._endpoint_direction_probs = np.zeros(shape, dtype=float)
        self._current_direction_probs = np.zeros(shape, dtype=float)
        slip_a, slip_b = self.spec.slip_map('source'), self.spec.slip_map('target')
        for s in range(n * n):
            valid = self._geometric_directions(s)
            self._valid_action_mask[s, valid] = True
            r, c = self.to_cell(s)
            for action in valid:
                dest = (r + DELTAS[action][0], c + DELTAS[action][1])
                perpendicular = [d for d in valid if d % 2 != action % 2]
                p_a = max(slip_a[r, c], slip_a[dest])
                p_b = max(slip_b[r, c], slip_b[dest])
                for target, slip in ((self._source_direction_probs, p_a),
                                     (self._endpoint_direction_probs, p_b),
                                     (self._current_direction_probs, p_a + self.delta * (p_b - p_a))):
                    target[s, action, action] = 1.0 - slip
                    target[s, action, perpendicular] += slip / len(perpendicular)
        for array in (self._valid_action_mask, self._source_direction_probs,
                      self._endpoint_direction_probs, self._current_direction_probs):
            array.flags.writeable = False

    @property
    def hazard_ids(self):
        return [self.to_id(cell) for cell in self.hazards]

    def is_hazard(self, cell):
        return tuple(cell) in self.hazards

    def slip_probability(self, state, action):
        """Probability that the commanded move does NOT go in the intended direction."""
        s, a = self._check_action(state, action)
        return float(1.0 - self._current_direction_probs[s, a, a])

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
        # Only multi-start worlds consume RNG here, so classic rollouts are unchanged.
        start = self.starts[int(self.rng.integers(len(self.starts)))] if len(self.starts) > 1 else self.starts[0]
        self.state = self.to_id(start)
        self.done = False
        return self.state

    def reward_done(self, next_state):
        cell = self.to_cell(next_state)
        if cell in self.hazards:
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
