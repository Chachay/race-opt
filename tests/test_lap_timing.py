import unittest
from unittest.mock import Mock

import numpy as np

from envs.race_env import RacingEnvBase
from tools.runner import RunConfig, run_episode


class TestLapTiming(unittest.TestCase):
    def setUp(self):
        self.env = RacingEnvBase(dt=0.05, enable_record=False)
        self.addCleanup(self.env.close)

    def project(self, progress):
        track = self.env.track_view()
        track.frenet_errors = Mock(side_effect=[
            {"s": p * track.L, "e_y": 0.0} for p in progress
        ])

    def test_interpolated_laps_in_runner(self):
        self.project([0.99, 1.03, 1.97, 2.01, 2.98, 3.02])
        agent = Mock()
        agent.act.return_value = np.zeros(2)
        metrics = run_episode(self.env, agent, RunConfig(max_steps=6, max_laps=3))
        # Crossing instants: 0.0625, 0.1875, 0.275 seconds.
        np.testing.assert_allclose(metrics["lap_times"], [0.0625, 0.125, 0.0875])

    def test_exact_hit_reverse_and_reset(self):
        self.env.reset()
        self.project([-0.01, 0.01, 0.99, 1.0, 0.99, 1.01])
        events = [self.env.step(np.zeros(2))[-1] for _ in range(6)]
        self.assertEqual([e["lap"] for e in events], [0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(events[3]["lap_cross_time"], 0.2)
        self.assertNotIn("lap_cross_time", events[-1])
        self.env.reset()
        self.assertEqual(self.env._last_s, 0.0)
