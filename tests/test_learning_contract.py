import importlib.util
import math
import unittest
from unittest.mock import Mock

import numpy as np

from agents.common.evaluation import evaluate
from agents.common.observation import canonical_observation
from agents.common.outcome import TaskConfig
from agents.common.training_env import OneLapTrainingEnv
from agents.ppo.agent import PPOAgent
from envs.race_env import RacingEnvBase
from envs.util.cubic_spline_path import CubicSplinePath
from envs.race_env import TrackView


class LearningContractTest(unittest.TestCase):
    def make_env(self, progress, errors=None, **kwargs):
        env = RacingEnvBase(enable_record=False, **kwargs)
        self.addCleanup(env.close)
        track = env.track_view()
        errors = [0.0] * len(progress) if errors is None else errors
        track.frenet_errors = Mock(side_effect=[
            {"s": p * track.L, "e_y": e} for p, e in zip(progress, errors)
        ])
        return env

    def score(self, progress, errors=None, limit=0.2):
        env = self.make_env(progress, errors)
        log = []
        wrapper = OneLapTrainingEnv(env, task=TaskConfig(limit), on_transition=log.append)
        wrapper.reset(seed=0)
        total = 0.0
        for _ in progress:
            obs, reward, done, truncated, info = wrapper.step([1.5, -1.5])
            total += reward
            self.assertFalse(truncated)
            if done:
                break
        self.assertTrue(done)
        self.assertAlmostEqual(total, info["task_score"])
        self.assertEqual(log[-1]["applied_action"], [1.0, -1.0])
        return total, info["race_outcome"], log

    def test_reward_order_and_raw_outcomes(self):
        stopped, timeout, _ = self.score([0., 0., 0., 0.])
        short, failed, _ = self.score([.1, .3], [0., .15])
        long, _, _ = self.score([.4, .8, .9], [0., 0., .15])
        slow, finished, _ = self.score([.2, .4, .8, 1.1])
        fast, _, _ = self.score([.6, 1.2])
        self.assertEqual(stopped, 0.)
        self.assertLess(stopped, short)
        self.assertLess(short, long)
        self.assertLess(long, slow)
        self.assertLess(slow, fast)
        self.assertTrue(timeout["timeout"])
        self.assertTrue(failed["dnf"])
        self.assertIsNone(failed["best_lap_time"])
        self.assertLess(failed["min_margin_m"], 0.0)
        self.assertTrue(finished["complete"])

    def test_reverse_progress(self):
        total, outcome, log = self.score([.3, .2, .1, .1])
        self.assertAlmostEqual(total, .1)
        self.assertLess(log[1]["reward"], 0.)
        self.assertTrue(outcome["timeout"])

    def test_crossing_with_failure_not_credited(self):
        total, outcome, _ = self.score([.95, 1.02], [0., .15])
        self.assertAlmostEqual(total, .95)
        self.assertEqual(outcome["completed_laps"], 0)
        self.assertTrue(outcome["dnf"])

    def test_crossing_after_deadline_not_credited(self):
        total, outcome, _ = self.score([.8, 1.02], limit=.075)
        self.assertAlmostEqual(total, .8)
        self.assertTrue(outcome["timeout"])
        self.assertIsNone(outcome["best_lap_time"])

    def test_crossing_before_deadline_credited(self):
        total, outcome, _ = self.score([.9, 1.2], limit=.075)
        self.assertTrue(outcome["complete"])
        self.assertAlmostEqual(outcome["lap_times"][0], .05 + .05 / 3)
        self.assertGreater(total, 1.)

    def test_deploy_consecutive_laps_and_failure(self):
        agent = Mock()
        agent.act.return_value = [0., 0.]
        for laps in (1, 3, 10):
            progress = [p for lap in range(laps) for p in (lap + .9, lap + 1.1)]
            env = self.make_env(progress)
            result = evaluate(env, agent, laps=laps)
            self.assertTrue(result["complete"])
            self.assertEqual(result["completed_laps"], laps)
            self.assertEqual(result["steps"], 2 * laps)
            self.assertAlmostEqual(result["lap_times"][0], .075)
            self.assertEqual(agent.reset.call_count, (1, 3, 10).index(laps) + 1)
        env = self.make_env([.9, 1.1, 1.9, 2.1], [0., 0., 0., .15])
        result = evaluate(env, agent, laps=3)
        self.assertEqual(result["completed_laps"], 1)
        self.assertIsNotNone(result["best_lap_time"])
        self.assertFalse(result["complete"])
        self.assertTrue(result["dnf"])

    def test_nondefault_width_rejected(self):
        env = RacingEnvBase(wL=.2, enable_record=False)
        with self.assertRaisesRegex(ValueError, "0.14"):
            OneLapTrainingEnv(env)

    def test_canonical_rigid_motion(self):
        env = RacingEnvBase(enable_record=False)
        obs, _ = env.reset()
        config_track = env.track_view()
        reference = canonical_observation(config_track, obs)
        xy = env.track[["X", "Y"]].to_numpy()
        for angle, translation in [(math.pi / 2, [2., -1.]), (math.pi, [-3., 4.]), (0., [4., 2.])]:
            c, s = math.cos(angle), math.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
            transformed = xy @ rotation.T + translation
            track = TrackView(CubicSplinePath(*transformed.T, close=True), True, .14, .14)
            rotated_obs = obs.astype(np.float64)
            rotated_obs[:2] = rotation @ obs[:2] + translation
            rotated_obs[2] += angle
            np.testing.assert_allclose(canonical_observation(track, rotated_obs), reference,
                                       atol=1e-6, rtol=0.)

    def test_frozen_agent_requests_deterministic_inference(self):
        env = RacingEnvBase(enable_record=False)
        obs, info = env.reset()
        model = Mock()
        model.predict.return_value = (np.array([.2, -.1]), None)
        agent = PPOAgent(model)
        agent.reset(env)
        np.testing.assert_array_equal(agent.act(env, obs, info), [.2, -.1])
        self.assertTrue(model.predict.call_args.kwargs["deterministic"])

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3")
                         and importlib.util.find_spec("torch"), "optional PPO dependencies not installed")
    def test_ppo_smoke(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        torch.set_num_threads(1)
        env = RacingEnvBase(enable_record=False)
        wrapper = OneLapTrainingEnv(env, task=TaskConfig(.2))
        check_env(wrapper)
        before = wrapper.total_steps
        model = PPO("MlpPolicy", wrapper, n_steps=8, batch_size=4, n_epochs=1,
                    gamma=1., seed=0, device="cpu")
        model.learn(total_timesteps=16)
        self.assertEqual(wrapper.total_steps - before, 16)
        params = [p.detach().clone() for p in model.policy.parameters()]
        result = evaluate(env, PPOAgent(model), laps=1, config=TaskConfig(.2))
        self.assertIn(result["status"], ("failure", "timeout", "complete"))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(params, model.policy.parameters())))


if __name__ == "__main__":
    unittest.main()
