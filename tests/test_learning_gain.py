import unittest

import numpy as np

from agents.experimental.learning_gain import fit_gain
from agents.experimental.experiment_gain_prediction import cross_validate, evaluate


class LearningGainTest(unittest.TestCase):
    def test_ridge_fit_and_constant_features(self):
        x = np.array([[1., 5.], [2., 5.], [3., 5.]])
        y = np.array([2., 4., 6.])
        model = fit_gain(x, y, ridge=1e-8)
        self.assertAlmostEqual(float(model.predict([4., 5.])), 8., places=6)
        self.assertEqual(model.coefficients[1], 0.)

    def rows(self):
        return [
            {"block": b, "method": method,
             "throttle_request": b * .1, "steer_request": j * .1,
             "predicted_progress_change": b * .001, "predicted_min_margin_change_m": j * .001,
             "observed_verified_gain": b * .01 + j * .001,
             "observed_trial_gain": 1. if j else 0.}
            for b in range(6) for j, method in enumerate(("selected", "uniform"))]

    def test_entire_block_is_excluded_from_fit(self):
        rows = self.rows()
        before = cross_validate(rows)
        for row in rows:
            if row["block"] == 2:
                row["observed_verified_gain"] += 100
                row["observed_trial_gain"] += 100
        after = cross_validate(rows)
        for original, changed in zip(before, after):
            if original["block"] == 2:
                self.assertEqual(original["predicted_gain"], changed["predicted_gain"])
                self.assertNotIn(2, changed["train_blocks"])

    def test_trial_score_oracle_never_used_as_model_input(self):
        rows = self.rows()
        before = cross_validate(rows)
        for row in rows:
            row["observed_trial_gain"] *= -99
        after = cross_validate(rows)
        self.assertEqual([r["predicted_gain"] for r in before],
                         [r["predicted_gain"] for r in after])
        result = evaluate(after)
        self.assertIn("observed_trial_score_oracle", result["pair_rankings"])

    def test_mean_predictor_ties_are_not_counted_as_wins(self):
        result = evaluate(cross_validate(self.rows()))
        self.assertEqual(result["pair_rankings"]["train_mean"]["ties"], 6)
        self.assertEqual(result["pair_rankings"]["train_mean"]["wins"], 0)


if __name__ == "__main__":
    unittest.main()
