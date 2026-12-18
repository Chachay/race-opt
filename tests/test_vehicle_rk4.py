"""Regression test for the gym-racecar RK4 stage convention."""
import unittest

import numpy as np

from envs.util.sim_model import VehicleSimModel


class TestVehicleRK4(unittest.TestCase):
    def test_fourth_order_convergence(self):
        # Positive speed and constant controls keep the dynamics smooth.
        def integrate(steps):
            car = VehicleSimModel()
            car.dq[0] = 1.5
            action = np.array([0.65, 0.08])
            for _ in range(steps):
                car.RK4(action, 0.1 / steps)
            return np.r_[car.x, car.dq]

        # Halving h should reduce successive differences by about 2**4.
        coarse, medium, fine = map(integrate, (10, 20, 40))
        ratio = (np.linalg.norm(coarse - medium, ord=np.inf)
                 / np.linalg.norm(medium - fine, ord=np.inf))
        self.assertAlmostEqual(np.log2(ratio), 4.0, delta=0.15)
