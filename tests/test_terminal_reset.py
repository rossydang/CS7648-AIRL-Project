"""Headless GUI regression tests; pygame is stubbed for keyboard handling only."""
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from airl_transfer.collect import TrajectoryCollector
from airl_transfer.environment import GridWorld, GRID_SIZES

P = types.ModuleType('pygame')
P.time = types.SimpleNamespace(get_ticks=lambda: 10_000)
for idx, name in enumerate(('K_UP', 'K_RIGHT', 'K_DOWN', 'K_LEFT', 'K_w', 'K_d', 'K_s', 'K_a',
                            'K_ESCAPE', 'K_r', 'K_TAB', 'K_p', 'K_g', 'K_MINUS', 'K_EQUALS',
                            'K_PLUS', 'K_t', 'K_RETURN', 'K_m')):
    setattr(P, name, idx + 1)


class TestImmediateTerminalReset(unittest.TestCase):
    def test_terminal_transition_saved_then_immediate_reset(self):
        with patch.dict(sys.modules, {'pygame': P}):
            gui_module = importlib.import_module('airl_transfer.gui')
            for n in GRID_SIZES:
                for task in ('source', 'target'):
                    with self.subTest(n=n, task=task), tempfile.TemporaryDirectory() as folder:
                        world = GridWorld(n, 4, task)
                        # Force the first action to land on the active goal.
                        # This isolates the GUI's terminal handling from random dynamics.
                        goal_state = world.to_id(world.goal)
                        start_state = world.state
                        world.transition_probabilities = lambda state, action: {goal_state: 1.0}
                        gui = object.__new__(gui_module.GUI)
                        gui.world = world
                        gui.collector = TrajectoryCollector(world, root=folder)
                        gui.episodes_saved = 0
                        gui.preview_action = 0
                        gui.last_message = ''
                        gui.bc_policy = None
                        gui.game_key(P.K_UP)
                        self.assertEqual(world.state, start_state)
                        self.assertFalse(world.done)
                        self.assertEqual(gui.last_outcome['kind'], 'goal')
                        self.assertEqual(gui.last_outcome['title'],
                                         'GOAL A REACHED!' if task == 'source' else 'GOAL B REACHED!')
                        self.assertEqual(gui.last_outcome['cell'], world.goal)
                        self.assertAlmostEqual(gui.last_outcome['reward'], world.goal_reward)
                        self.assertIn(gui.last_outcome["title"], gui.last_message)
                        self.assertEqual(gui.episodes_saved, 1)
                        self.assertEqual(gui.collector.trajectory, [])
                        episode_files = list(Path(folder).rglob('episode_*.json'))
                        self.assertEqual(len(episode_files), 1)
                        episode = json.loads(episode_files[0].read_text())
                        self.assertTrue(episode['completed'])
                        self.assertEqual(episode['final_state'], goal_state)
                        self.assertEqual(len(episode['transitions']), 1)
                        self.assertEqual(episode['transitions'][0][0], start_state)
                        self.assertEqual(episode['transitions'][0][2], goal_state)
                        self.assertTrue(episode['transitions'][0][4])
                        # Next action begins a new episode from start, and is
                        # not interpreted as a second request to reset.
                        world.transition_probabilities = lambda state, action: {start_state: 1.0}
                        gui.game_key(P.K_RIGHT)
                        self.assertEqual(gui.episodes_saved, 1)
                        self.assertEqual(len(gui.collector.trajectory), 1)
                        self.assertEqual(gui.collector.trajectory[0][0], start_state)
                        self.assertFalse(gui.collector.trajectory[0][4])
                        self.assertEqual(gui.last_outcome['kind'], 'goal')

    def test_no_large_overlay(self):
        with patch.dict(sys.modules, {'pygame': P}):
            gui_module = importlib.import_module('airl_transfer.gui')
            self.assertFalse(hasattr(gui_module.GUI, 'draw_terminal_notice'))
            self.assertFalse(hasattr(gui_module.GUI, 'terminal_notice_active'))

    def test_wall_key_ignored_without_logging(self):
        with patch.dict(sys.modules, {'pygame': P}):
            gui_module = importlib.import_module('airl_transfer.gui')
            for n in GRID_SIZES:
                with self.subTest(n=n), tempfile.TemporaryDirectory() as folder:
                    world = GridWorld(n, 5, 'target')
                    gui = object.__new__(gui_module.GUI)
                    gui.world = world
                    gui.collector = TrajectoryCollector(world, root=folder)
                    gui.episodes_saved = 0
                    gui.preview_action = 0
                    gui.last_message = ''
                    gui.bc_policy = None
                    state = world.state
                    gui.game_key(P.K_LEFT)  # Start is on leftmost column
                    gui.game_key(P.K_DOWN)  # Start is on bottom row
                    self.assertEqual(world.state, state)
                    self.assertEqual(gui.collector.trajectory, [])
                    self.assertIn('blocked by a wall', gui.last_message)
                    self.assertEqual(gui.episodes_saved, 0)
                    self.assertFalse(list(Path(folder).rglob('episode_*.json')))
                    gui.game_key(P.K_TAB)
                    self.assertIn(gui.preview_action, world.valid_actions(state))
                    gui.game_key(P.K_UP)
                    self.assertEqual(len(gui.collector.trajectory), 1)

    def test_wumpus_also_resets(self):
        with patch.dict(sys.modules, {'pygame': P}):
            gui_module = importlib.import_module('airl_transfer.gui')
            with tempfile.TemporaryDirectory() as folder:
                world = GridWorld(3, 3, 'source')
                start_state = world.state
                danger_state = world.to_id(world.wumpus)
                world.transition_probabilities = lambda state, action: {danger_state: 1.0}
                gui = object.__new__(gui_module.GUI)
                gui.world = world
                gui.collector = TrajectoryCollector(world, root=folder)
                gui.episodes_saved = 0
                gui.preview_action = 0
                gui.last_message = ''
                gui.bc_policy = None
                gui.game_key(P.K_UP)
                self.assertEqual(world.state, start_state)
                self.assertFalse(world.done)
                self.assertEqual(gui.last_outcome['title'], 'HIT THE WUMPUS!')
                self.assertEqual(gui.last_outcome['cell'], world.wumpus)
                self.assertAlmostEqual(gui.last_outcome['reward'], world.wumpus_penalty)
                self.assertIn("HIT THE WUMPUS!", gui.last_message)
                episode = json.loads(next(Path(folder).rglob('episode_*.json')).read_text())
                self.assertEqual(episode['final_state'], danger_state)
                self.assertTrue(episode['completed'])
                self.assertEqual(episode['transitions'][0][3], world.wumpus_penalty)


if __name__ == '__main__':
    unittest.main()
