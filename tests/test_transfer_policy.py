import unittest

import numpy as np

from airl_transfer.environment import GridWorld
from airl_transfer.train_airl import soft_value_iteration, terminal_states
from airl_transfer.run_airl_policy import summarize
from airl_transfer.transfer_policy import (arrival_values, source_bc_policy, target_uncertainty, transfer_policy,
                             value_shift)


class TestTransferPolicy(unittest.TestCase):
    def setUp(self):
        self.world = GridWorld(5, 5, 'source')
        self.valid = self.world.action_mask()
        self.terminal = terminal_states(self.world)

    def test_beta_zero_reproduces_soft_value_iteration_policy(self):
        rewards = np.random.default_rng(0).normal(size=self.valid.shape)
        _, Q, pi = soft_value_iteration(self.world.transition_tensor(), rewards, self.valid,
                                        self.terminal, temperature=0.25)
        U = np.random.default_rng(1).uniform(size=Q.shape)
        result = transfer_policy(Q, U, self.valid, self.terminal, alpha=4.0, beta=0.0)
        self.assertTrue(np.allclose(result, pi))
        self.assertTrue(np.all(result[~self.valid] == 0))
        self.assertTrue(np.all(result[self.terminal] == 0))

    def test_unobserved_and_single_sample_pairs_are_uncertain(self):
        world = GridWorld(5, 5, 'target')
        s = world.to_id(world.start)
        up, right = 0, 1
        once = [[(s, up, world.moved(s, up), -0.01, False)]]
        for prior in (0.0, 1.0):
            U, T_hat, n = target_uncertainty(once, world, prior=prior)
            self.assertEqual(n[s, up], 1)
            self.assertAlmostEqual(U[s, right], np.log(2))  # unobserved: max entropy
            self.assertTrue(np.allclose(T_hat.sum(axis=2)[self.valid & (n > 0)], 1.0))
        self.assertEqual(target_uncertainty(once, world, prior=0.0)[0][s, up], 0.0)
        self.assertGreater(target_uncertainty(once, world, prior=1.0)[0][s, up], 0.0)

    def test_beta_moves_probability_away_from_uncertain_actions(self):
        Q = np.where(self.valid, 0.0, -np.inf)
        U = np.zeros_like(Q)
        s = self.world.to_id(self.world.start)
        U[s, 0] = 1.0
        pi = transfer_policy(Q, U, self.valid, self.terminal, alpha=1.0, beta=2.0)
        self.assertAlmostEqual(pi[s].sum(), 1.0)
        self.assertLess(pi[s, 0], pi[s, 1])

    def test_value_shift_penalizes_moves_whose_b_outcomes_are_worse(self):
        ns = self.world.size ** 2
        goal = self.world.to_id(self.world.goal)
        V = np.zeros(ns)
        V[3] = 0.5
        W = arrival_values(V, self.terminal, goal)
        self.assertEqual(W[goal], 0.5)
        self.assertTrue(np.all(W[self.world.hazard_ids] == V[~self.terminal].min()))

        T_A = self.world.transition_tensor()
        self.assertTrue(np.allclose(value_shift(T_A, T_A, W, self.valid), 0.0))
        s, a = self.world.to_id((2, 1)), 0  # UP, next to the Wumpus at (2, 2)
        T_B = T_A.copy()
        T_B[s, a] = 0.0
        T_B[s, a, self.world.hazard_ids[0]] = 1.0  # B always sends this move into the Wumpus
        W[:] = 1.0
        W[self.terminal] = 0.0
        D = value_shift(T_A, T_B, W, self.valid)
        self.assertGreater(D[s, a], 0.5)
        self.assertTrue(np.allclose(np.delete(D.ravel(), s * 4 + a), 0.0))

    def test_bc_uses_demo_frequencies_and_uniform_fallback(self):
        s = self.world.to_id(self.world.start)
        episodes = [[(s, 0, 0, 0, False), (s, 0, 0, 0, False), (s, 1, 0, 0, False)]]
        pi, unvisited = source_bc_policy(episodes, self.valid, self.terminal)
        self.assertTrue(np.allclose(pi[s], [2 / 3, 1 / 3, 0, 0]))
        self.assertEqual(unvisited, int((~self.terminal).sum()) - 1)
        other = s - self.world.size
        self.assertTrue(np.allclose(pi[other], self.valid[other] / self.valid[other].sum()))
        self.assertTrue(np.all(pi[self.terminal] == 0))

    def test_steps_to_goal_only_counts_successes(self):
        records = [{'outcome': 'goal_a', 'steps': 4, 'return': 1.0},
                   {'outcome': 'goal_a', 'steps': 8, 'return': 1.0},
                   {'outcome': 'wumpus', 'steps': 2, 'return': -1.0}]
        stats = summarize(records)
        self.assertEqual(stats['mean_steps_to_goal'], 6.0)
        self.assertTrue(np.isnan(summarize(records[2:])['mean_steps_to_goal']))


if __name__ == '__main__':
    unittest.main()
