import unittest

from include.atmosphere import Atmos
from include.config import CONFIG
from include.propulsion import Propulsion


class PropulsionTests(unittest.TestCase):
    def test_zero_throttle_produces_zero_thrust(self):
        propulsion = Propulsion(throttle=0.0, velocity=100.0)

        self.assertEqual(propulsion.thrust(), 0.0)

    def test_thrust_matches_configured_reference_conditions(self):
        engine = CONFIG["engine"]
        atmosphere = Atmos()
        propulsion = Propulsion(
            throttle=0.5,
            velocity=engine["V_reference_mps"],
        )
        expected = 0.5 * engine["Tmax"] * (
            atmosphere.air_density_kgpm3 / engine["rho_reference_kgpm3"]
        ) ** engine["nrho"]

        self.assertAlmostEqual(propulsion.thrust(), expected)
