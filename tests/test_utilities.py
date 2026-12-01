import unittest

from include.utilities import Utilities


class UtilitiesTests(unittest.TestCase):
    def test_midpoint_integrator_integrates_quadratic(self):
        result = Utilities().Integrator_mid(lambda x: x * x, 0.0, 1.0)

        self.assertAlmostEqual(result, 1.0 / 3.0, places=4)

    def test_midpoint_integrator_handles_reversed_bounds(self):
        result = Utilities().Integrator_mid(lambda x: x, 1.0, 0.0)

        self.assertAlmostEqual(result, -0.5)
