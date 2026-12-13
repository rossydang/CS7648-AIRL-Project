import tempfile
import unittest
from pathlib import Path

import numpy as np

from airl_transfer.collect import load_trajectories
from airl_transfer.environment import GridWorld
from airl_transfer.generate_demos import generate
from airl_transfer.run_airl_policy import configure_evaluation_world
from airl_transfer.run_experiment import BatchEvaluator, main as run_experiment, summarize
from airl_transfer.worlds import CLASSIC, SCENARIOS


class TestScenarioWorlds(unittest.TestCase):
    def test_transitions_are_distributions_over_legal_moves(self):
        for name in SCENARIOS:
            for task, level in (('source', 0), ('target', 0), ('target', 5), ('target', 10)):
                world = GridWorld(None, level, task, scenario=name)
                T = world.transition_tensor()
                valid = world.action_mask()
                self.assertTrue(np.allclose(T[valid].sum(axis=1), 1.0), (name, task, level))
                self.assertTrue(np.all(T[~valid] == 0), (name, task, level))

    def test_target_structure_is_present_at_every_delta(self):
        for level in (0, 10):
            b = GridWorld(None, level, 'target', scenario='new_hazard')
            self.assertIn((3, 0), b.hazards)
            self.assertEqual(GridWorld(None, level, 'target', scenario='shifted_start').starts, ((6, 0),))
        self.assertNotIn((3, 0), GridWorld(None, 0, 'source', scenario='new_hazard').hazards)
        delta0 = GridWorld(None, 0, 'target', scenario='bridge')
        source = GridWorld(None, 0, 'source', scenario='bridge')
        self.assertTrue(np.allclose(delta0.transition_tensor(), source.transition_tensor()))

    def test_stepping_onto_ice_only_makes_that_action_uncertain(self):
        world = GridWorld(None, 10, 'target', scenario='bridge')
        s = world.to_id((3, 1))  # bridge starts at (3, 2) to the right
        slips = [world.slip_probability(s, a) for a in world.valid_actions(s)]
        self.assertAlmostEqual(world.slip_probability(s, 1), 0.5)
        self.assertEqual(sorted(slips)[0], sorted(slips)[-2])  # every other action keeps the base slip
        self.assertLess(sorted(slips)[0], 0.5)

    def test_patchy_variants_share_world_a_and_source_data(self):
        names = [n for n in SCENARIOS if n.startswith('patchy_ice')]
        reference = GridWorld(None, 0, 'source', scenario=names[0]).transition_tensor()
        for name in names[1:]:
            self.assertTrue(np.allclose(GridWorld(None, 0, 'source', scenario=name).transition_tensor(), reference))
        with tempfile.TemporaryDirectory() as tmp:
            generate(GridWorld(None, 0, 'source', seed=1, scenario=names[0]), 3, tmp, 100)
            generate(GridWorld(None, 10, 'target', seed=1, scenario=names[0]), 2, tmp, 100)
            for name in names:
                self.assertEqual(len(load_trajectories(tmp, 7, 'source', world=name)), 3)
            self.assertEqual(len(load_trajectories(tmp, 7, 'target', 10, world=names[0])), 2)
            self.assertEqual(len(load_trajectories(tmp, 7, 'target', 10, world=names[1])), 0)
            self.assertEqual(len(load_trajectories(tmp, 7, 'source', world='bridge')), 0)
            self.assertEqual(len(load_trajectories(tmp, 5, 'source', world=CLASSIC)), 0)


class TestBatchEvaluator(unittest.TestCase):
    def test_matches_deterministic_outcomes(self):
        world = configure_evaluation_world(7, 'target', 10, 0, seed=0, world='new_hazard')
        policy = np.zeros((49, 4))
        policy[:, 0] = world.action_mask()[:, 0]  # always UP when possible
        policy[policy.sum(axis=1) == 0, 1] = 1.0
        run = BatchEvaluator(world, 100).run(policy, 300, seed=0)
        stats = summarize(run)
        self.assertAlmostEqual(stats['goal_a_success_rate'] + stats['hazard_rate'] + stats['timeout_rate'], 1.0)
        # Start (6,0) going UP hits the new B pit at (3,0) unless a slip moves it sideways.
        self.assertGreater(stats['hazard_rate'], 0.5)
        self.assertTrue(np.all(run['start'] == world.to_id((6, 0))))


class TestRunExperiment(unittest.TestCase):
    def test_quick_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            generate(GridWorld(None, 0, 'source', seed=1, scenario='new_hazard'), 8, tmp / 'data', 100)
            generate(GridWorld(None, 10, 'target', seed=2, scenario='new_hazard'), 5, tmp / 'data', 100)
            out = run_experiment(['--world', 'new_hazard', '--data-root', str(tmp / 'data'), '--quick',
                                  '--tune-episodes', '20', '--test-episodes', '30', '--airl-iterations', '2',
                                  '--no-plots', '--output', str(tmp / 'out')])
            for name in ('report.md', 'comparison.csv', 'search.csv', 'episodes.csv', 'config.json',
                         'airl/airl_model.npz', 'deltas/delta_10/policies.npz', 'inputs/manifest.csv'):
                self.assertTrue((out / name).exists(), name)
            copied = load_trajectories(out / 'inputs' / 'data', 7, 'target', 10, world='new_hazard')
            self.assertEqual(len(copied), 5)


if __name__ == '__main__':
    unittest.main()
