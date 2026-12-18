"""Run with python -m unittest discover -s tests -p test_mpcc_stability.py."""
import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("casadi"), "requires CasADi with IPOPT")
class TestMPCC(unittest.TestCase):
    def setUp(self):
        from agents.mpcc.agent import CasadiMPCC, MPCCConfig
        from envs.race_env import RacingEnvBase
        self.env = RacingEnvBase(enable_record=False)
        self.addCleanup(self.env.close)
        obs, _ = self.env.reset(seed=0)
        self.x = obs.astype(float)
        self.ctrl = CasadiMPCC(None, MPCCConfig(N=4), self.env.track_view())

    def test_shift_and_reanchor(self):
        c = self.ctrl
        u, diag = c.solve(self.x)
        self.assertTrue(diag["ok"], diag)
        old = c._z_prev.copy()
        # Simulate a new projection outside the old progress trust region.
        measured = old[7:14].copy()
        measured[6] += 0.4
        guess = c._initial_guess(measured)
        np.testing.assert_allclose(guess[:7], measured)
        np.testing.assert_allclose(guess[c._nX:-3], old[c._nX+3:])
        np.testing.assert_allclose(guess[13:c._nX-7:7], old[20:c._nX:7] + 0.4)
        np.testing.assert_allclose(guess[c._nX-7:c._nX],
                                   c._step(guess[c._nX-14:c._nX-7], guess[-3:]).full().ravel())
        np.testing.assert_allclose(c._pack_P(measured, guess[6:c._nX:7])[-3:], [*u[:2], 1])
        np.testing.assert_array_equal(c._z_prev, old)

    def test_straight_running_lateral_modes(self):
        # The old 50 ms Euler map amplified these damped modes.
        for speed in (0.3, 0.5, 1.0, 2.0):
            x = self.x.copy()
            x[3] = speed
            def lateral(d):
                return self.ctrl._step(x+d, [0.4, 0, speed]).full().ravel()[4:6]
            jac = np.column_stack([(lateral(d)-lateral(-d))/2e-6
                                   for d in np.eye(7)[4:6]*1e-6])
            self.assertLess(max(abs(np.linalg.eigvals(jac))), 1, speed)

    def test_failed_solve_clears_plan(self):
        c = self.ctrl
        u, diag = c.solve(self.x)
        self.assertTrue(diag["ok"], diag)
        from unittest.mock import Mock
        c._solver = Mock()
        c._solver.stats.return_value = {"return_status": "Maximum_Iterations_Exceeded"}
        fallback, diag = c.solve(self.x)
        self.assertFalse(diag["ok"])
        np.testing.assert_array_equal(fallback, u)
        self.assertIsNone(c._z_prev)
        self.assertIsNone(c._last_plan)
