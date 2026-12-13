"""Registry of world layouts ("scenarios") for source World A and target World B.

`wumpus` is the original 5x5 (or 3/7/9) KL-calibrated world and keeps its
exact original dynamics. Every other scenario is a fixed 7x7 layout with
structured slip dynamics:

  * A commanded legal move goes in the intended direction with probability
    1 - slip(s, a); the slip mass is split evenly over the legal directions
    perpendicular to the intended one.
  * slip(s, a) = max(slip_map[s], slip_map[s + a]): an action is as slippery as
    the most slippery of the cell you stand on and the cell you step onto.
    Stepping onto ice therefore raises the entropy of *that action only*,
    so the uncertainty penalty can see ice one step ahead.
  * World B at shift level delta uses slip_B,delta = (1 - delta) slip_A + delta slip_B,full.

Structural changes (B start, B-only hazards) are present at every delta level;
delta only scales the dynamics shift. Evaluation of transfer always pursues
Goal A in World B (B hazards, B start states, B dynamics; Goal B traversable).
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CLASSIC = 'wumpus'
SCENARIO_DYNAMICS_VERSION = 'scenario_slip_v1'


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    description: str
    question: str
    size: int
    goal_a: tuple
    goal_b: tuple
    starts_a: tuple
    starts_b: tuple
    hazards_a: tuple
    hazards_b: tuple
    base_slip_a: float = 0.05
    base_slip_b: float = 0.15
    slip_cells_a: dict = field(default_factory=dict)  # cell -> slip, overrides base in A
    slip_cells_b: dict = field(default_factory=dict)  # cell -> slip, overrides base in B (delta=1)
    source_name: str | None = None  # scenarios with identical World A share source demos
    max_steps: int = 100
    collection_hint: str = ''

    @property
    def data_source_name(self):
        return self.source_name or self.name

    def slip_map(self, task):
        base = self.base_slip_a if task == 'source' else self.base_slip_b
        cells = self.slip_cells_a if task == 'source' else self.slip_cells_b
        grid = np.full((self.size, self.size), base, dtype=float)
        for (r, c), value in cells.items():
            grid[r, c] = value
        return grid

    def to_dict(self):
        def cells(items):
            return [list(c) for c in items]
        return {
            'name': self.name, 'title': self.title, 'description': self.description,
            'question': self.question, 'size': self.size,
            'goal_a': list(self.goal_a), 'goal_b': list(self.goal_b),
            'starts_a': cells(self.starts_a), 'starts_b': cells(self.starts_b),
            'hazards_a': cells(self.hazards_a), 'hazards_b': cells(self.hazards_b),
            'base_slip_a': self.base_slip_a, 'base_slip_b': self.base_slip_b,
            'slip_cells_a': [[r, c, v] for (r, c), v in sorted(self.slip_cells_a.items())],
            'slip_cells_b': [[r, c, v] for (r, c), v in sorted(self.slip_cells_b.items())],
            'source_name': self.data_source_name, 'max_steps': self.max_steps,
            'dynamics_version': SCENARIO_DYNAMICS_VERSION,
            'slip_rule': 'slip(s,a)=max(map[s], map[s+a]); slip mass split over legal perpendicular directions; '
                         'B_delta = (1-delta)*A + delta*B_full',
        }


def _neighbors(cell, size):
    r, c = cell
    return [(r + dr, c + dc) for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1))
            if 0 <= r + dr < size and 0 <= c + dc < size]


def _patchy_ice_cells(size, hazards, reserved, variant, count=None):
    """Ice placement for the patchy-ice variants (deterministic)."""
    blocked = set(hazards) | set(reserved)
    near = sorted({n for h in hazards for n in _neighbors(h, size)} - blocked)
    count = count or len(near)
    if variant == 'near':
        return near
    free = [(r, c) for r in range(size) for c in range(size) if (r, c) not in blocked]
    if variant == 'far':
        dist = {cell: min(abs(cell[0] - h[0]) + abs(cell[1] - h[1]) for h in hazards) for cell in free}
        return sorted(sorted(free, key=lambda cell: (-dist[cell], cell))[:count])
    if variant == 'random':
        rng = np.random.default_rng(7)
        pick = rng.choice(len(free), size=count, replace=False)
        return sorted(free[i] for i in pick)
    raise ValueError(variant)


def _build():
    scenarios = {}

    # ------------------------------------------------------------------ bridge
    #    0 1 2 3 4 5 6
    # 0  . . . . . . B
    # 1  . . . . . . .
    # 2  . . X X X . .
    # 3  S = ~ ~ ~ = A        = paved (slip 0 in A), ~ bridge (slip 0 in A, icy in B)
    # 4  . . X X X . .
    # 5  . . . . . . .
    # 6  . . . . . . .
    pits = ((2, 2), (2, 3), (2, 4), (4, 2), (4, 3), (4, 4))
    bridge = ((3, 2), (3, 3), (3, 4))
    paved = ((3, 1), (3, 5))
    scenarios['bridge'] = Scenario(
        name='bridge', title='Bridge vs detour',
        description='A short bridge between two pit rows leads straight to Goal A. In A the bridge '
                    'is paved (no slip); in B it is icy and slipping sideways drops you into a pit. '
                    'A long detour along the top or bottom edge is always safe.',
        question='Does the uncertainty penalty steer the A policy off the icy bridge onto the detour?',
        size=7, goal_a=(3, 6), goal_b=(0, 6), starts_a=((3, 0),), starts_b=((3, 0),),
        hazards_a=pits, hazards_b=pits, base_slip_a=0.05, base_slip_b=0.10,
        slip_cells_a={cell: 0.0 for cell in bridge + paved},
        slip_cells_b={cell: 0.5 for cell in bridge},
        collection_hint='SOURCE: walk to A, normally across the bridge. TARGET: walk to B; '
                        'avoid the icy bridge (detour along the top) like a careful expert would.')

    # ----------------------------------------------------------- shifted start
    #    0 1 2 3 4 5 6
    # 0  B . . . . . A
    # 1  . . . . . . .
    # 2  . . X . . . .
    # 3  . . . . X . .
    # 4  . X . . . . .
    # 5  . . . . . X .
    # 6  Sb . . . . . Sa
    pits = ((2, 2), (3, 4), (4, 1), (5, 5))
    scenarios['shifted_start'] = Scenario(
        name='shifted_start', title='Shifted start state',
        description='Source demos start in the bottom-right corner and walk up the right edge to A. '
                    'In World B the agent starts in the bottom-left corner, in states the source '
                    'demonstrations never visited, and must cross a field of scattered pits.',
        question='Do AIRL values generalise to unvisited states where BC can only act uniformly?',
        size=7, goal_a=(0, 6), goal_b=(0, 0), starts_a=((6, 6),), starts_b=((6, 0),),
        hazards_a=pits, hazards_b=pits, base_slip_a=0.05, base_slip_b=0.20,
        collection_hint='SOURCE: start bottom-right, reach A (top-right). '
                        'TARGET: start bottom-left, reach B (top-left).')

    # -------------------------------------------------------------- patchy ice
    #    0 1 2 3 4 5 6
    # 0  B . . . . . A
    # 1  . . . . X . .
    # 2  . . . . . . .
    # 3  . . X . . . .
    # 4  . . . . . X .
    # 5  . . . . . . .
    # 6  S . . . . . .
    pits = ((1, 4), (3, 2), (4, 5))
    reserved = ((6, 0), (0, 6), (0, 0))
    variants = {
        'near': ('ice next to pits',
                 'Ice covers the cells next to pits, so high entropy really is dangerous.',
                 'Does the entropy penalty help when uncertainty and danger coincide?'),
        'far': ('ice far from pits',
                'Ice covers the cells furthest from any pit; slipping there costs time but is harmless, '
                'while the ice-free cells hug the pits.',
                'Does the entropy penalty hurt when uncertainty and danger are anti-correlated?'),
        'random': ('randomly placed ice',
                   'Ice covers randomly chosen cells (fixed seed), same number as the near variant.',
                   'What does the entropy penalty do when ice is unrelated to danger?'),
    }
    for variant, (short, text, question) in variants.items():
        ice = _patchy_ice_cells(7, pits, reserved, variant)
        scenarios[f'patchy_ice_{variant}'] = Scenario(
            name=f'patchy_ice_{variant}', title=f'Patchy ice ({short})',
            description='World A has uniform low slip. In World B some cells are icy (slip 0.5): ' + text,
            question=question,
            size=7, goal_a=(0, 6), goal_b=(0, 0), starts_a=((6, 0),), starts_b=((6, 0),),
            hazards_a=pits, hazards_b=pits, base_slip_a=0.05, base_slip_b=0.10,
            slip_cells_b={cell: 0.5 for cell in ice}, source_name='patchy_ice',
            collection_hint='SOURCE demos are shared by all patchy-ice variants. '
                            'TARGET: reach B; the panel shows which moves are slippery.')

    # -------------------------------------------------------------- new hazard
    #    0 1 2 3 4 5 6
    # 0  A . . B . . .
    # 1  . . . . . . .
    # 2  . . . . . . .
    # 3  N X X X X X .      N = pit that exists only in World B (closes the short gap)
    # 4  . . . . . . .
    # 5  . . . . . . .
    # 6  S . . . . . .
    wall = ((3, 1), (3, 2), (3, 3), (3, 4), (3, 5))
    scenarios['new_hazard'] = Scenario(
        name='new_hazard', title='New hazard in B',
        description='A row of pits has gaps at both ends. The A route uses the short left gap. '
                    'In World B a new pit closes the left gap, so the agent must use the far right gap.',
        question='Can Target demos of a different goal warn the A policy about a hazard it never saw?',
        size=7, goal_a=(0, 0), goal_b=(0, 3), starts_a=((6, 0),), starts_b=((6, 0),),
        hazards_a=wall, hazards_b=wall + ((3, 0),), base_slip_a=0.05, base_slip_b=0.15,
        collection_hint='SOURCE: reach A through the left gap. TARGET: the left gap is now a pit; '
                        'reach B through the right gap.')
    _check_shared_sources(scenarios)
    return scenarios


def _check_shared_sources(scenarios):
    groups = {}
    for s in scenarios.values():
        key = (s.size, s.goal_a, s.starts_a, s.hazards_a, s.base_slip_a,
               tuple(sorted(s.slip_cells_a.items())))
        groups.setdefault(s.data_source_name, set()).add(key)
    for name, keys in groups.items():
        if len(keys) != 1:
            raise RuntimeError(f'Scenarios sharing source data "{name}" have different World A')


SCENARIOS = _build()
WORLD_NAMES = (CLASSIC,) + tuple(SCENARIOS)


def get_scenario(name):
    if name == CLASSIC:
        return None
    try:
        return SCENARIOS[name]
    except KeyError:
        raise ValueError(f'Unknown world "{name}". Choose from: {", ".join(WORLD_NAMES)}') from None


def data_world_name(world, task):
    """Name stored in demonstration files; patchy-ice variants share source data."""
    scenario = get_scenario(world)
    if scenario is None or task != 'source':
        return world
    return scenario.data_source_name


def default_max_steps(world):
    scenario = get_scenario(world)
    return 60 if scenario is None else scenario.max_steps


def default_grid_size(world, requested=None):
    scenario = get_scenario(world)
    if scenario is None:
        return 5 if requested is None else requested
    if requested is not None and requested != scenario.size:
        raise ValueError(f'World "{world}" is fixed at {scenario.size}x{scenario.size}')
    return scenario.size


def data_folder(root, world, size, delta_level, task):
    if world == CLASSIC:
        return Path(root) / f'grid_{size}x{size}' / f'delta_{delta_level:02d}' / task
    return Path(root) / data_world_name(world, task) / f'delta_{delta_level:02d}' / task


def airl_model_dir(root, world, size):
    """Default AIRL output folder; patchy-ice variants share one source model."""
    if world == CLASSIC:
        return Path(root) / 'policies' / f'grid_{size}x{size}' / 'airl_source'
    return Path(root) / 'policies' / data_world_name(world, 'source') / 'airl_source'
