import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch
    from agents.experimental.policy import FeedbackPolicy
    from agents.experimental.policy_update import UpdateConfig, raw_targets, update_from_trial


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency missing")
class PolicyTransferTest(unittest.TestCase):
    def test_raw_target_preserves_saturated_mean_when_action_unchanged(self):
        raw = torch.tensor([[1.8, -2.0], [1.8, -.2], [.2, -.1]])
        nominal = raw.clamp(-1., 1.)
        applied = torch.tensor([[1., -1.], [.8, -.2], [1., -.1]])
        target, changed = raw_targets(raw, nominal, applied)
        torch.testing.assert_close(target, torch.tensor([[1.8, -2.], [.8, -.2], [1., -.1]]))
        self.assertEqual(changed.sum().item(), 2)

    def fake_pair(self, change):
        base = FeedbackPolicy(seed=7)
        features = np.ones((3, base.observation_config.size), dtype=np.float32) * .3
        with torch.no_grad():
            nominal = base(torch.as_tensor(features)).clamp(-1., 1.).numpy()
        applied = nominal.copy()
        applied[1, 1] = np.clip(applied[1, 1] + change, -1., 1.)
        samples = [SimpleNamespace(canonical=tuple(x)) for x in features] + [
            SimpleNamespace(canonical=tuple(features[-1]))]
        def transitions(y):
            return [SimpleNamespace(nominal_action=tuple(n), applied_action=tuple(p),
                                    actual_residual=tuple(p - n)) for n, p in zip(nominal, y)]
        reference = SimpleNamespace(rollout_id="ref", reference_id=None, transitions=transitions(nominal),
                                    samples=samples, steps=3, condition=("fixed",))
        trial = SimpleNamespace(reference_id="ref", prefix_matched=True, policy_id=base.fingerprint(),
                                transitions=transitions(applied), samples=samples, steps=3,
                                condition=reference.condition, task_score=-1.)
        return base, reference, trial

    def test_null_intervention_cannot_drift(self):
        base, ref, trial = self.fake_pair(0.)
        candidate, result = update_from_trial(base, ref, trial)
        self.assertEqual(base.fingerprint(), candidate.fingerprint())
        self.assertEqual(result["gradient_steps"], 0)
        self.assertEqual(result["reference_action_rmse"], 0.)

    def test_negative_score_not_gated_and_source_stays_frozen(self):
        base, ref, trial = self.fake_pair(.1)
        original = base.fingerprint()
        candidate, result = update_from_trial(base, ref, trial, config=UpdateConfig(3e-4, 10, 1.))
        self.assertEqual(base.fingerprint(), original)
        self.assertNotEqual(original, candidate.fingerprint())
        self.assertEqual(result["gradient_steps"], 10)
        self.assertLess(result["final_imitation_mse"], result["initial_imitation_mse"])

    def test_reject_mismatched_policy(self):
        base, ref, trial = self.fake_pair(.1)
        trial.policy_id = "wrong"
        with self.assertRaisesRegex(ValueError, "matched trial"):
            update_from_trial(base, ref, trial)


class TransferSummaryTest(unittest.TestCase):
    def test_trials_and_verified_gains_not_confused(self):
        from agents.experimental.experiment_transfer import summarize
        records = [
            {"block": 0, "method": "selected", "trial_score": .2, "assessment_score": .05,
             "new_steps": 10, "assessment_outcome": {"status": "failure"}},
            {"block": 0, "method": "uniform", "trial_score": .05, "assessment_score": .2,
             "new_steps": 20, "assessment_outcome": {"status": "failure"}},
        ]
        s = summarize(records, .1)
        self.assertEqual(s["trial_improvements"], 1)
        self.assertEqual(s["verified_improvements"], 1)
        self.assertEqual(s["trial_positive_verified_nonpositive"], 1)
        self.assertEqual(s["trial_nonpositive_verified_positive"], 1)
        self.assertEqual(s["paired_verified_uniform_wins"], 1)
        self.assertAlmostEqual(s["trial_verified_spearman"], -1.)


if __name__ == "__main__":
    unittest.main()
