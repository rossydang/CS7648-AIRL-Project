"""Regression suite for KL-calibrated source/target Wumpus dynamics."""
import tempfile
import unittest

import numpy as np
from airl_transfer.environment import (GRID_SIZES, GridWorld, MIN_ENDPOINT_KL_NATS,
                         MAX_ENDPOINT_KL_NATS, kl_divergence)
from airl_transfer.collect import TrajectoryCollector, load_trajectories, mle_transition_model
from airl_transfer.policy import behavior_clone, save_bc_policy


class TestWallSafeKLDynamics(unittest.TestCase):
    def test_grid_sizes_fixed_wumpus_and_deterministic_seed(self):
        self.assertEqual(GRID_SIZES, (3, 5, 7, 9))
        for n in GRID_SIZES:
            a = GridWorld(n, 7, 'source', seed=1)
            b = GridWorld(n, 7, 'target', seed=999)
            c = GridWorld(n, 0, 'source')
            self.assertEqual(a.wumpus, b.wumpus)
            self.assertEqual(a.wumpus, (n // 2, n // 2))
            self.assertEqual(a.goal_a, b.goal_a)
            self.assertEqual(a.goal_b, b.goal_b)
            self.assertTrue(np.array_equal(a.transition_tensor(), c.transition_tensor()))
            self.assertTrue(np.array_equal(a.action_mask(), b.action_mask()))
        with self.assertRaises(ValueError):
            GridWorld(10)

    def test_valid_rows_intended_probability_and_no_wall_movements(self):
        for n in GRID_SIZES:
            for task in ('source', 'target'):
                for level in (0, 1, 5, 10):
                    w = GridWorld(n, level, task)
                    T = w.transition_tensor()
                    mask = w.action_mask()
                    self.assertTrue(np.allclose(T.sum(axis=2)[mask], 1.0, atol=1e-12))
                    self.assertTrue(np.all(T.sum(axis=2)[~mask] == 0.0))
                    for s in range(n*n):
                        for a in range(4):
                            if not mask[s, a]:
                                with self.assertRaises(ValueError):
                                    w.direction_probabilities(s, a)
                                with self.assertRaises(ValueError):
                                    w.transition_probabilities(s, a)
                                continue
                            probs = w.direction_probabilities(s, a)
                            self.assertAlmostEqual(probs.sum(), 1, places=12)
                            self.assertGreaterEqual(probs[a], 0.5 - 1e-14)
                            if task == 'source':
                                self.assertGreaterEqual(probs[a], 0.7 - 1e-14)
                                self.assertLessEqual(probs[a], 0.9 + 1e-14)
                            self.assertTrue(np.all(probs >= 0))
                            for direction in range(4):
                                if not mask[s, direction]:
                                    self.assertEqual(probs[direction], 0.0)
                            outcomes = w.transition_probabilities(s, a)
                            self.assertAlmostEqual(sum(outcomes.values()), 1.0, places=12)
                            self.assertNotIn(s, outcomes)  # NO wall-induced self loops
                            self.assertTrue(all(w.is_valid_action(s, d) for d in w.valid_actions(s)))

    def test_endpoints_and_exact_kl_scaling_for_every_level(self):
        for n in GRID_SIZES:
            source = GridWorld(n, 0, 'source')
            full = GridWorld(n, 10, 'target')
            models = [GridWorld(n, level, 'target') for level in range(11)]
            for s in range(n*n):
                for a in source.valid_actions(s):
                    p = source.direction_probabilities(s, a)
                    end = full.direction_probabilities(s, a)
                    end_kl = kl_divergence(p, end)
                    self.assertGreaterEqual(end_kl + 1e-12, MIN_ENDPOINT_KL_NATS)
                    self.assertLessEqual(end_kl - 1e-12, MAX_ENDPOINT_KL_NATS)
                    self.assertGreaterEqual(end[a], 0.5)
                    for level, w in enumerate(models):
                        q = w.direction_probabilities(s, a)
                        self.assertAlmostEqual(kl_divergence(p, q),
                                               end_kl * level / 10, delta=1e-10)
                        self.assertAlmostEqual(w.kl_divergence(s, a),
                                               end_kl * level / 10, delta=1e-10)
                        self.assertAlmostEqual(w.endpoint_kl_divergence(s, a), end_kl,
                                               delta=1e-12)
                        self.assertGreaterEqual(q[a], 0.5 - 1e-12)

    def test_blocked_action_is_rejected_without_changing_state(self):
        for n in GRID_SIZES:
            w = GridWorld(n, 5, 'target', seed=31)
            initial_state = w.state
            self.assertNotIn(2, w.valid_actions(initial_state)) # DOWN hits bottom wall
            self.assertNotIn(3, w.valid_actions(initial_state)) # LEFT hits left wall
            for a in (2, 3):
                with self.assertRaises(ValueError):
                    w.step(a)
                self.assertEqual(w.state, initial_state)
                self.assertFalse(w.done)
            # Step 1000 times to ensure no wall step ever gets through.
            for i in range(1000):
                if w.done:
                    w.reset()
                old = w.state
                legal = w.valid_actions(old)
                action = legal[i % len(legal)]
                sn, _, _ = w.step(action)
                self.assertNotEqual(sn, old)

    def test_logging_and_policy_all_sizes(self):
        with tempfile.TemporaryDirectory() as folder:
            for n in GRID_SIZES:
                for task in ('source', 'target'):
                    w = GridWorld(n, 4, task, seed=123)
                    c = TrajectoryCollector(w, root=folder)
                    s = w.state
                    sn, reward, done = w.step(0)
                    c.record(s, 0, sn, reward, done)
                    path = c.save()
                    self.assertIsNotNone(path)
                    episodes = load_trajectories(folder, grid_size=n, task=task, delta_level=4)
                    self.assertEqual(len(episodes), 1)
                    learned, observed = mle_transition_model(episodes, n*n)
                    self.assertTrue(observed[s, 0])
                    self.assertAlmostEqual(learned[s, 0].sum(), 1)
                    policy = behavior_clone(episodes, n*n)
                    self.assertEqual(policy['greedy_actions'][s], 0)
                    policy, outfile = save_bc_policy(w, data_root=folder,
                                                     policy_root=folder+'/policies')
                    self.assertTrue(outfile.exists())
                    self.assertEqual(policy['num_transitions'], 1)


if __name__ == '__main__':
    unittest.main()
