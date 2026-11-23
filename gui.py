"""Pygame expert demonstration collector. Run: python gui.py"""
import pygame
from environment import GridWorld, GRID_SIZES, ACTIONS
from collect import TrajectoryCollector
from policy import save_bc_policy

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

    def write(self, value, x, y, color=TEXT, font=None):
        self.screen.blit((font or self.font).render(str(value), True, color), (x, y))

    def start(self):
        self.world = GridWorld(self.size, self.delta, self.task)
        self.collector = TrajectoryCollector(self.world)
        self.bc_policy = None
        self.last_outcome = None
        self.preview_action = self.world.valid_actions(self.world.state)[0]
        self.mode = 'game'
        self.last_message = 'Arrows/WASD: move | TAB: preview | P: BC policy | R: reset | ESC: menu'

    def save_episode(self, completed):
        path = self.collector.save(completed=completed)
        if path:
            self.episodes_saved += 1
            self.last_message = f'Saved episode: {path.name}'

    def menu_key(self, key):
        if key == pygame.K_g:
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
                if self.world.to_cell(next_state) == self.world.wumpus:
                    title = 'HIT THE WUMPUS!'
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
        self.write('AIRL / WUMPUS', 65, 65, font=self.big)
        self.write('Manual expert demonstration collection', 65, 115, MUTED)
        items = [
            ('G', 'Grid size', f'{self.size} x {self.size}'),
            ('LEFT / RIGHT', 'Dynamics shift level', f'{self.delta} / 10  (delta = {self.delta / 10:.1f})'),
            ('T', 'Collection task', 'SOURCE: Goal A, T_A' if self.task == 'source' else 'TARGET: Goal B, T_B^delta'),
        ]
        for i, (hotkey, label, value) in enumerate(items):
            y = 200 + i * 120
            pygame.draw.rect(self.screen, PANEL, (60, y, 960, 96), border_radius=12)
            self.write(label, 85, y + 14, MUTED)
            self.write(value, 85, y + 45)
            self.write(f'[{hotkey}]', 790, y + 42, GOAL_B)
        self.write('ENTER  Start collecting', 65, 615, GOAL_A)
        self.write('Source: 70-90% intended. Target: at least 50% intended.', 65, 674, MUTED, self.small)
        self.write('Wall directions have 0% probability; wall-pointing actions are blocked.', 65, 701, MUTED, self.small)
        self.write('Target shift: KL(A || B_delta) = delta * KL(A || B_1); full KL >= 0.05.', 65, 728, MUTED, self.small)

    def draw_game(self):
        w = self.world
        self.write(f'{w.size}x{w.size} | {w.task.upper()} | shift level {w.delta_level} | effective delta={w.delta:.1f}', 35, 20)
        self.write('Arrow/WASD: act   TAB: preview   P: save policy   R: reset   ESC: menu', 35, 53, MUTED, self.small)
        cell = min(590 // w.size, 112)
        x0, y0 = 35, 110
        for r in range(w.size):
            for c in range(w.size):
                rect = pygame.Rect(x0 + c * cell, y0 + r * cell, cell, cell)
                pygame.draw.rect(self.screen, PANEL, rect)
                pygame.draw.rect(self.screen, GRID, rect, 1)
                cx, cy = rect.center
                if (r, c) == w.goal_a:
                    pygame.draw.circle(self.screen, GOAL_A, (cx, cy), max(8, cell // 5), 3)
                    self.write('A', cx - 6, cy - 13, GOAL_A)
                if (r, c) == w.goal_b:
                    pygame.draw.circle(self.screen, GOAL_B, (cx, cy), max(8, cell // 5), 3)
                    self.write('B', cx - 6, cy - 13, GOAL_B)
                if (r, c) == w.wumpus:
                    self.write('W', cx - 12, cy - 19, DANGER, self.big)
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
        self.write(f'Direction total: {sum(direction_probs)*100:.2f}%', px + 5, 379, MUTED, self.small)
        self.write('Possible next cells:', px, 414)
        probabilities = w.transition_probabilities(w.state, self.preview_action)
        for i, (sn, prob) in enumerate(sorted(probabilities.items(), key=lambda item: -item[1])):
            self.write(f'{w.to_cell(sn)}  [s={sn}]    {prob * 100:6.2f}%', px + 5, 448 + i * 30,
                       TEXT, self.small)
        self.write(f'KL(A || active) = {w.kl_divergence(w.state, self.preview_action):.4f} nats',
                   px, 575, MUTED, self.small)
        self.write(f'Full-shift KL = {w.endpoint_kl_divergence(w.state, self.preview_action):.4f} nats',
                   px, 600, MUTED, self.small)
        self.write(f'Saved episodes: {self.episodes_saved}', px, 633, GOAL_A)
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
        self.write('A = source goal   B = target goal   W = fixed Wumpus   Blue = agent', 35, 783, MUTED, self.small)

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


if __name__ == '__main__':
    GUI().run()
