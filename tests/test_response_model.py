import unittest
import numpy as np
from agents.experimental.response_model import fit_local_response


class ResponseModelTest(unittest.TestCase):
    def test_held_out_linear_response_and_zero_anchor(self):
        x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        true = np.array([[[2., 3.], [4., -5.]], [[3., -2.], [1., 3.]]])
        y = np.einsum("nf,tfc->ntc", x, true)
        model = fit_local_response(x, y, command_scale=1., ridge=1e-8)
        test = np.array([.5, -.5])
        np.testing.assert_allclose(model.predict(test), np.einsum("f,tfc->tc", test, true), atol=1e-7)
        np.testing.assert_array_equal(model.predict([0., 0.]), np.zeros((2, 2)))

    def test_do_not_fit_rank_deficient_missing_time(self):
        x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        y = np.ones((4, 2, 3))
        y[2:, 1] = np.nan
        model = fit_local_response(x, y, command_scale=1.)
        self.assertTrue(model.fitted_mask[0])
        self.assertFalse(model.fitted_mask[1])
        self.assertEqual(model.ranks[1], 1)
        self.assertTrue(np.isnan(model.predict([1., 1.])[1]).all())

    def test_quadratic_heldout_on_actual_registered_split(self):
        from agents.experimental.experiment_a import command, TRAIN, HELD_OUT, AMPLITUDE
        from agents.experimental.response_model import features
        train = np.asarray([command(i) for i in TRAIN])
        true = np.arange(10, dtype=float).reshape(5, 2)
        targets = (features(train, AMPLITUDE, 2) @ true)[:, None, :]
        model = fit_local_response(train, targets, command_scale=AMPLITUDE, degree=2, ridge=1e-8)
        self.assertTrue(model.fitted_mask[0])
        for i in HELD_OUT:
            expected = features(command(i), AMPLITUDE, 2) @ true
            np.testing.assert_allclose(model.predict(command(i))[0], expected, atol=1e-6, rtol=0)

    def test_metrics_use_identical_measured_rows(self):
        from agents.experimental.experiment_a import metrics, HORIZON, CHANNELS
        y = np.ones((HORIZON + 1, len(CHANNELS)))
        y[0] = 0
        y[-1] = np.nan
        p = y * .5
        p[-2] = np.nan
        r = metrics([{"targets": y, "linear": p, "reference_margin": np.zeros(HORIZON + 1)}], "linear")
        self.assertEqual(r["observed_samples"], HORIZON - 1)
        self.assertEqual(r["scored_samples"], HORIZON - 2)
        self.assertEqual(r["full_windows_scored"], 0)
        self.assertAlmostEqual(r["relative_error_reduction"]["position_rmse_m"], .5)
        self.assertAlmostEqual(r["relative_error_reduction"]["margin_rmse_m"], .5)


if __name__ == "__main__":
    unittest.main()
