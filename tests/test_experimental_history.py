import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from agents.common.observation import canonical_observation
from agents.common.outcome import TaskConfig
from envs.race_env import RacingEnvBase

if importlib.util.find_spec("torch"):
    import torch
    from agents.experimental.collector import FixedPolicyCollector
    from agents.experimental.history import History, Intervention, fixed_anchor_states
    from agents.experimental.policy import FeedbackPolicy


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency missing")
class ExperimentalHistoryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env = RacingEnvBase(enable_record=False, max_episode_time=2.)
        self.addCleanup(self.env.close)
        self.policy = FeedbackPolicy(seed=7)
        self.collector = FixedPolicyCollector(self.env, self.policy, task=TaskConfig(.5))

    def test_policy_deterministic_and_independent_rng(self):
        rng = torch.random.get_rng_state().clone()
        same = FeedbackPolicy(seed=7)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(same.fingerprint(), self.policy.fingerprint())
        self.assertNotEqual(FeedbackPolicy(seed=8).fingerprint(), same.fingerprint())
        obs, info = self.env.reset(seed=0)
        np.testing.assert_array_equal(same.act(self.env, obs, info), self.policy.act(self.env, obs, info))

    def test_reference_zero_intervention_and_history_roundtrip(self):
        ref = self.collector.collect_reference(seed=0)
        trial = self.collector.collect_trial(ref.rollout_id, Intervention(2, [(0., 0.)] * 3))
        self.assertTrue(trial.prefix_matched)
        self.assertEqual(ref.steps, trial.steps)
        self.assertEqual(trial.actual_residual_energy, 0.)
        response = self.collector.history.response(trial.rollout_id, horizon_steps=ref.steps + 3)
        self.assertTrue(np.allclose(response.delta_states[response.matched_mask], 0.))
        self.assertFalse(response.matched_mask[-1])
        self.assertTrue(np.isnan(response.delta_states[-1]).all())
        self.assertEqual(response.delta_score, 0.)
        history = self.collector.history
        self.assertEqual(history.total_steps, ref.steps + trial.steps)
        self.assertAlmostEqual(history.physical_time_s, history.total_steps * .05)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            history.save(path)
            restored = History.load(path)
            self.assertEqual(restored.rollouts, history.rollouts)
            self.assertEqual(restored.total_steps, history.total_steps)

    def test_censored_step_limit_is_not_task_outcome(self):
        ref = self.collector.collect_reference(max_steps=6)
        self.assertEqual(ref.steps, 6)
        self.assertEqual(ref.outcome["status"], "censored")
        self.assertIsNone(ref.task_score)
        self.assertFalse(ref.outcome["dnf"])
        self.assertFalse(ref.outcome["timeout"])
        trial = self.collector.collect_trial(ref.rollout_id, Intervention(1, [(0., .1)] * 5),
                                            horizon_steps=3)
        self.assertEqual(trial.steps, 4)
        self.assertEqual(trial.support_steps, 3)
        self.assertEqual(trial.outcome["status"], "censored")
        self.assertIsNone(trial.task_score)
        self.assertTrue(trial.prefix_matched)
        response = self.collector.history.response(trial.rollout_id, horizon_steps=3)
        self.assertIsNone(response.delta_score)
        self.assertIsNone(response.delta_min_margin_m)
        self.assertIsNone(response.delta_valid_progress)
        self.assertTrue(response.matched_mask.all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            self.collector.history.save(path)
            result = History.load(path)
            self.assertEqual(result.rollouts, self.collector.history.rollouts)

    def test_nonzero_intervention_clips_and_preserves_prefix(self):
        ref = self.collector.collect_reference()
        anchor = 2
        trial = self.collector.collect_trial(ref.rollout_id, Intervention(anchor, [(0., 2.)] * 20))
        self.assertTrue(trial.prefix_matched)
        self.assertEqual(trial.support_steps, ref.steps - anchor)
        self.assertGreater(trial.actual_intervention_steps, 0)
        self.assertEqual(trial.transitions[0].actual_residual, (0., 0.))
        step = trial.transitions[anchor]
        self.assertEqual(step.requested_residual, (0., 2.))
        self.assertEqual(step.applied_action[1], 1.)
        self.assertAlmostEqual(step.actual_residual[1], 1. - step.nominal_action[1], places=6)
        self.assertGreater(trial.actual_residual_energy, 0.)
        response = self.collector.history.response(trial.rollout_id)
        self.assertGreater(np.max(np.abs(response.delta_states[response.matched_mask])), 0.)
        self.assertEqual(self.collector.policy_id, self.collector.policy.fingerprint())
        self.assertEqual(self.policy.fingerprint(), self.collector.policy_id)

    def test_unmatched_prefix_is_logged_but_not_a_response(self):
        ref = self.collector.collect_reference()
        trial = self.collector.collect_trial(ref.rollout_id, Intervention(1, [(0., 0.)]))
        sample = trial.samples[0]
        altered = replace(sample, raw=(sample.raw[0] + .01,) + sample.raw[1:])
        unmatched = replace(trial, rollout_id=self.collector.history.next_id(),
                            samples=(altered,) + trial.samples[1:], prefix_matched=False)
        self.collector.history.append(unmatched)
        self.assertEqual(self.collector.history.total_steps, ref.steps + 2 * trial.steps)
        with self.assertRaisesRegex(ValueError, "reproducible"):
            self.collector.history.response(unmatched.rollout_id)

    def test_unequal_length_mask_never_invents_states(self):
        ref = self.collector.collect_reference()
        trial = self.collector.collect_trial(ref.rollout_id, Intervention(1, [(0., 0.)]))
        shorter_steps = trial.steps - 2
        shorter = replace(trial, rollout_id=self.collector.history.next_id(),
                          samples=trial.samples[:shorter_steps + 1],
                          transitions=trial.transitions[:shorter_steps],
                          outcome={**trial.outcome, "steps": shorter_steps,
                                   "status": "failure", "best_lap_time": None})
        self.collector.history.append(shorter)
        response = self.collector.history.response(shorter.rollout_id)
        self.assertTrue(response.reference_mask[-1])
        self.assertFalse(response.trial_mask[-1])
        self.assertTrue(np.isnan(response.delta_states[-1]).all())
        self.assertIsNone(response.delta_lap_time_s)

    def test_reject_different_policy_or_reference_outside_prefix(self):
        ref = self.collector.collect_reference()
        with self.assertRaisesRegex(ValueError, "before the reference"):
            self.collector.collect_trial(ref.rollout_id, Intervention(ref.steps, [(0., .1)]))
        other = FixedPolicyCollector(self.env, FeedbackPolicy(seed=8),
                                     history=self.collector.history, task=TaskConfig(.5))
        with self.assertRaisesRegex(ValueError, "different policy"):
            other.collect_trial(ref.rollout_id, Intervention(1, [(0., .1)]))
        self.assertEqual(self.collector.history.total_steps, ref.steps)

    def test_frozen_snapshot_survives_source_policy_update(self):
        ref = self.collector.collect_reference()
        with torch.no_grad():
            self.policy.network[-1].bias.add_(.5)
        self.assertNotEqual(self.policy.fingerprint(), ref.policy_id)
        trial = self.collector.collect_trial(ref.rollout_id, Intervention(1, [(0., 0.)]))
        self.assertTrue(trial.prefix_matched)
        self.assertEqual(trial.policy_id, ref.policy_id)

    def test_fixed_anchor_frame_under_rigid_transform(self):
        raw = np.array([[1., 2., .7, 1., .1, .2, .3], [2., 1., 1.2, 2., .5, .3, .5]])
        reference = fixed_anchor_states(raw, raw[0])
        angle = 2.1
        c, s = np.cos(angle), np.sin(angle)
        transformed = raw.copy()
        transformed[:, :2] = raw[:, :2] @ np.array([[c, s], [-s, c]]) + [5., -3.]
        transformed[:, 2] += angle
        np.testing.assert_allclose(reference, fixed_anchor_states(transformed, transformed[0]), atol=1e-12)
        np.testing.assert_allclose(reference[0, :3], 0., atol=1e-12)
        np.testing.assert_allclose(reference[0, 3:5], raw[0, 3:5], atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Optional SB3 missing")
    def test_ppo_actor_diagnostic_parity(self):
        from stable_baselines3 import PPO
        from agents.common.training_env import OneLapTrainingEnv
        model = PPO("MlpPolicy", OneLapTrainingEnv(self.env), n_steps=8, batch_size=4,
                    seed=9, device="cpu")
        diagnostic = FeedbackPolicy.from_ppo(model)
        raw, info = self.env.reset()
        features = canonical_observation(self.env.track_view(), raw)
        expected, _ = model.predict(features, deterministic=True)
        np.testing.assert_allclose(diagnostic.act(self.env, raw, info), expected, atol=1e-7, rtol=0.)


if __name__ == "__main__":
    unittest.main()
