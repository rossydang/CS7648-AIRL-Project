"""Pygame expert demonstration collector. Run: python scripts/gui.py

Menu: M cycles the world layout (classic Wumpus, bridge, shifted start,
patchy ice variants, new hazard), G the grid size (classic only),
LEFT/RIGHT the shift level delta, T source/target task.
"""
import textwrap

import numpy as np
import pygame
from airl_transfer.environment import GridWorld, GRID_SIZES, ACTIONS
from airl_transfer.collect import DATA_ROOT, TrajectoryCollector, load_trajectories
from airl_transfer.policy import save_bc_policy
from airl_transfer.worlds import CLASSIC, WORLD_NAMES, data_folder, get_scenario

WIDTH, HEIGHT = 1100, 820
BG = (19, 25, 39)
PANEL = (30, 40, 57)
TEXT = (233, 239, 248)
MUTED = (160, 176, 195)
GRID = (75, 91, 111)
AGENT = (70, 185, 255)
GOAL_A = (86, 215, 142)
GOAL_B = (247, 192, 85)
DANGER = (239, 98, 104)
ICE = (120, 200, 255)
START = (180, 140, 255)
KEY_TO_ACTION = {pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3,
                 pygame.K_w: 0, pygame.K_d: 1, pygame.K_s: 2, pygame.K_a: 3}
ARROWS = ('↑', '→', '↓', '←')


class GUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption('AIRL Wumpus | Demonstration Collector')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('arial', 22)
        self.small = pygame.font.SysFont('arial', 17)
        self.big = pygame.font.SysFont('arial', 35, bold=True)
        self.arrow_font = pygame.font.SysFont('dejavusans', 26, bold=True)
        self.world_name = CLASSIC
        self.size = 5
        self.delta = 0
        self.task = 'source'
        self.mode = 'menu'
        self.world = None
        self.collector = None
        self.bc_policy = None
        self.preview_action = 0
        self.last_message = 'Choose settings and press ENTER.'
        self.episodes_saved = 0
        self.last_outcome = None  # Most recent terminal event; persists until another run
        self.episodes_on_disk = 0

    def write(self, value, x, y, color=TEXT, font=None):
        self.screen.blit((font or self.font).render(str(value), True, color), (x, y))

    def start(self):
        size = self.size if self.world_name == CLASSIC else None
        self.world = GridWorld(size, self.delta, self.task, scenario=self.world_name)
        self.collector = TrajectoryCollector(self.world)
        self.episodes_on_disk = len(load_trajectories(DATA_ROOT, self.world.size, self.task, self.delta,
                                                      dynamics_seed=self.world.dynamics_seed,
                                                      world=self.world_name))
        self.bc_policy = None
        self.last_outcome = None
        self.preview_action = self.world.valid_actions(self.world.state)[0]
        self.mode = 'game'
        self.last_message = 'Arrows/WASD: move | TAB: preview | P: BC policy | R: reset | ESC: menu'

    def save_episode(self, completed):
        path = self.collector.save(completed=completed)
        if path:
            self.episodes_saved += 1
            self.episodes_on_disk = getattr(self, 'episodes_on_disk', 0) + 1
            self.last_message = f'Saved episode: {path.name}'

    def menu_key(self, key):
        if key == pygame.K_m:
            self.world_name = WORLD_NAMES[(WORLD_NAMES.index(self.world_name) + 1) % len(WORLD_NAMES)]
        elif key == pygame.K_g and self.world_name == CLASSIC:
            self.size = GRID_SIZES[(GRID_SIZES.index(self.size) + 1) % len(GRID_SIZES)]
        elif key in (pygame.K_LEFT, pygame.K_MINUS):
            self.delta = max(0, self.delta - 1)
        elif key in (pygame.K_RIGHT, pygame.K_EQUALS, pygame.K_PLUS):
            self.delta = min(10, self.delta + 1)
        elif key == pygame.K_t:
            self.task = 'target' if self.task == 'source' else 'source'
        elif key == pygame.K_RETURN:
            self.start()

    def game_key(self, key):
        if key == pygame.K_ESCAPE:
            if self.collector.trajectory:
                self.save_episode(False)
            self.mode = 'menu'
        elif key == pygame.K_r:
            if self.collector.trajectory:
                self.save_episode(False)
            self.world.reset()
            self.preview_action = self.world.valid_actions(self.world.state)[0]
            self.last_message = 'Episode reset.'
        elif key == pygame.K_TAB:
            valid = self.world.valid_actions(self.world.state)
            valid_after = [a for a in valid if a > self.preview_action]
            self.preview_action = valid_after[0] if valid_after else valid[0]
        elif key == pygame.K_p:
            # Save the current partial trajectory so policy includes all recorded actions.
            if self.collector.trajectory:
                self.save_episode(self.world.done)
            self.bc_policy, path = save_bc_policy(self.world)
            self.last_message = f'Policy saved: {path} ({self.bc_policy["num_transitions"]} actions)'
        elif key in KEY_TO_ACTION:
            action = KEY_TO_ACTION[key]
            if not self.world.is_valid_action(self.world.state, action):
                self.last_message = f'{ACTIONS[action]} is blocked by a wall; no step recorded.'
                return
            self.preview_action = action
            # Terminal episodes are reset immediately when they finish.
            # No movement key should be consumed just to perform a reset.
            state = self.world.state
            next_state, reward, done = self.world.step(action)
            self.collector.record(state, action, next_state, reward, done)
            self.last_message = f'{ACTIONS[action]}: {state} -> {next_state} | reward={reward:+.2f}'
            if not self.world.is_valid_action(self.world.state, self.preview_action):
                self.preview_action = self.world.valid_actions(self.world.state)[0]
            if done:
                # Capture the outcome BEFORE resetting: the active goal differs
                # between source and target. Don't record the reset as a step.
                if self.world.to_cell(next_state) in self.world.hazards:
                    title = 'HIT THE WUMPUS!' if self.world.scenario == CLASSIC else 'FELL INTO A PIT!'
                    kind = 'wumpus'
                else:
                    goal_name = 'A' if self.world.task == 'source' else 'B'
                    title = f'GOAL {goal_name} REACHED!'
                    kind = 'goal'
                self.last_outcome = {
                    'kind': kind,
                    'title': title,
                    'cell': self.world.to_cell(next_state),
                    'reward': float(reward),
                }
                self.save_episode(True)
                self.world.reset()
                if not self.world.is_valid_action(self.world.state, self.preview_action):
                    self.preview_action = self.world.valid_actions(self.world.state)[0]
                self.last_message = f'{title} Episode saved. Agent returned to start.'

    def draw_menu(self):
        spec = get_scenario(self.world_name)
        self.write('AIRL / WUMPUS', 65, 40, font=self.big)
        self.write('Manual expert demonstration collection', 65, 88, MUTED)
        world_label = 'Classic Wumpus (KL-calibrated random dynamics)' if spec is None else \
            f'{spec.title}  [{self.world_name}]'
        size_label = f'{self.size} x {self.size}' if spec is None else f'{spec.size} x {spec.size} (fixed for this world)'
        goal_text = 'SOURCE: Goal A, World A dynamics' if self.task == 'source' else \
            'TARGET: Goal B, World B dynamics at this delta'
        items = [
            ('M', 'World layout', world_label),
            ('G', 'Grid size', size_label),
            ('LEFT / RIGHT', 'Dynamics shift level', f'{self.delta} / 10  (delta = {self.delta / 10:.1f})'),
            ('T', 'Collection task', goal_text),
        ]
        for i, (hotkey, label, value) in enumerate(items):
            y = 135 + i * 92
            pygame.draw.rect(self.screen, PANEL, (60, y, 960, 80), border_radius=12)
            self.write(label, 85, y + 8, MUTED)
            self.write(value, 85, y + 40)
            self.write(f'[{hotkey}]', 790, y + 36, GOAL_B)
        if spec is None:
            notes = ['Source: 70-90% intended. Target: at least 50% intended. Wall-pointing actions are blocked.',
                     'Target shift: KL(A || B_delta) = delta * KL(A || B_1); full KL >= 0.05.']
        else:
            notes = textwrap.wrap(spec.description, 105) + textwrap.wrap('Collect: ' + spec.collection_hint, 105)
            if spec.source_name and self.task == 'source':
                notes.append(f'Source demos are stored once for all "{spec.source_name}" variants.')
        for i, line in enumerate(notes[:7]):
            self.write(line, 65, 510 + i * 25, MUTED, self.small)
        folder = data_folder(DATA_ROOT, self.world_name, spec.size if spec else self.size, self.delta, self.task)
        self.write(f'Saving to: {folder}', 65, 700, MUTED, self.small)
        self.write('ENTER  Start collecting', 65, 740, GOAL_A)

    def draw_game(self):
        w = self.world
        self.write(f'{w.scenario} {w.size}x{w.size} | {w.task.upper()} | shift level {w.delta_level} | '
                   f'effective delta={w.delta:.1f}', 35, 20)
        self.write('Arrow/WASD: act   TAB: preview   P: save policy   R: reset   ESC: menu', 35, 53, MUTED, self.small)
        cell = min(590 // w.size, 112)
        x0, y0 = 35, 110
        slip = self.cell_slip(w)
        for r in range(w.size):
            for c in range(w.size):
                rect = pygame.Rect(x0 + c * cell, y0 + r * cell, cell, cell)
                level = min(1.0, slip[r, c] / 0.5) if slip is not None else 0.0
                fill = tuple(int(p + (i - p) * level * 0.55) for p, i in zip(PANEL, ICE))
                pygame.draw.rect(self.screen, fill, rect)
                pygame.draw.rect(self.screen, GRID, rect, 1)
                cx, cy = rect.center
                if slip is not None and (r, c) not in w.hazards:
                    self.write(f'{slip[r, c]:.2f}', rect.right - 38, rect.bottom - 20, MUTED, self.small)
                if (r, c) in w.starts:
                    self.write('S', rect.left + 4, rect.bottom - 22, START, self.small)
                if (r, c) == w.goal_a:
                    pygame.draw.circle(self.screen, GOAL_A, (cx, cy), max(8, cell // 5), 3)
                    self.write('A', cx - 6, cy - 13, GOAL_A)
                if (r, c) == w.goal_b:
                    pygame.draw.circle(self.screen, GOAL_B, (cx, cy), max(8, cell // 5), 3)
                    self.write('B', cx - 6, cy - 13, GOAL_B)
                if (r, c) in w.hazards:
                    if w.scenario == CLASSIC:
                        self.write('W', cx - 12, cy - 19, DANGER, self.big)
                    else:
                        pygame.draw.rect(self.screen, (60, 20, 26), rect.inflate(-6, -6), border_radius=6)
                        self.write('X', cx - 10, cy - 19, DANGER, self.big)
                if self.bc_policy:
                    action = self.bc_policy['greedy_actions'][w.to_id((r, c))]
                    if action is not None:
                        self.write(ARROWS[action], rect.left + 4, rect.top + 3, GOAL_B, self.arrow_font)
                if (r, c) == w.to_cell(w.state):
                    pygame.draw.circle(self.screen, AGENT, (cx, cy + cell // 4), max(6, cell // 9))
        px = 665
        self.write('TRUE TRANSITION MODEL', px, 110)
        self.write(f'Current state: {w.state} {w.to_cell(w.state)}', px, 150, MUTED, self.small)
        if not w.is_valid_action(w.state, self.preview_action):
            self.preview_action = w.valid_actions(w.state)[0]
        self.write(f'Preview intended: {ACTIONS[self.preview_action]}', px, 181, GOAL_B)
        self.write('Actual movement direction:', px, 220)
        direction_probs = w.direction_probabilities(w.state, self.preview_action)
        for direction, prob in enumerate(direction_probs):
            label = ACTIONS[direction]
            if not w.is_valid_action(w.state, direction):
                label += ' (WALL)'
            elif direction == self.preview_action:
                label += ' (intended)'
            elif direction == (self.preview_action + 2) % 4:
                label += ' (opposite)'
            self.write(f'{label:<20} {prob * 100:5.2f}%', px + 5, 253 + direction * 31,
                       MUTED if not w.is_valid_action(w.state, direction) else
                       GOAL_A if direction == self.preview_action else TEXT, self.small)
        probs = np.array(list(w.transition_probabilities(w.state, self.preview_action).values()))
        entropy = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum())
        self.write(f'Slip {w.slip_probability(w.state, self.preview_action) * 100:.1f}% | '
                   f'entropy {entropy:.3f} nats', px + 5, 379, GOAL_B, self.small)
        self.write('Possible next cells:', px, 414)
        probabilities = w.transition_probabilities(w.state, self.preview_action)
        for i, (sn, prob) in enumerate(sorted(probabilities.items(), key=lambda item: -item[1])):
            self.write(f'{w.to_cell(sn)}  [s={sn}]    {prob * 100:6.2f}%', px + 5, 448 + i * 30,
                       TEXT, self.small)
        self.write(f'KL(A || active) = {w.kl_divergence(w.state, self.preview_action):.4f} nats',
                   px, 575, MUTED, self.small)
        self.write(f'Full-shift KL = {w.endpoint_kl_divergence(w.state, self.preview_action):.4f} nats',
                   px, 600, MUTED, self.small)
        self.write(f'Saved now: {self.episodes_saved} | on disk for this setting: '
                   f'{getattr(self, "episodes_on_disk", 0)}', px, 633, GOAL_A, self.small)
        if self.bc_policy:
            self.write(f'BC policy: {self.bc_policy["num_observed_states"]}/{w.size * w.size} states',
                       px, 666, GOAL_B, self.small)
            self.write('Yellow arrows = most common action', px, 694, MUTED, self.small)
        else:
            self.write('Press P to generate a BC policy', px, 666, GOAL_B, self.small)
        # Persistent bottom status reports the last terminal event; no overlay.
        if self.last_outcome:
            outcome = self.last_outcome
            color = GOAL_A if outcome['kind'] == 'goal' else DANGER
            self.write(f'Last episode: {outcome["title"]}  Cell {outcome["cell"]}',
                       35, 715, color, self.small)
        else:
            self.write('Last episode: none yet', 35, 715, MUTED, self.small)
        self.write(self.last_message[:116], 35, 752, MUTED, self.small)
        legend = ('A = source goal   B = target goal   W = fixed Wumpus   Blue = agent' if w.scenario == CLASSIC else
                  'A/B = goals   X = pit   S = start   shading/number = cell slip   Blue = agent')
        self.write(legend, 35, 783, MUTED, self.small)

    @staticmethod
    def cell_slip(world):
        """Per-cell slip of the active world (scenario worlds only)."""
        if world.spec is None:
            return None
        a, b = world.spec.slip_map('source'), world.spec.slip_map('target')
        return a + world.delta * (b - a)

    def run(self):
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if self.collector and self.collector.trajectory:
                        self.save_episode(False)
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if self.mode == 'menu':
                        self.menu_key(event.key)
                    else:
                        self.game_key(event.key)
            self.screen.fill(BG)
            self.draw_menu() if self.mode == 'menu' else self.draw_game()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()


def main():
    GUI().run()


if __name__ == '__main__':
    main()
