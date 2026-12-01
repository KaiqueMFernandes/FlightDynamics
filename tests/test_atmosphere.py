import math
import unittest

from include.atmosphere import Atmos


class AtmosphereTests(unittest.TestCase):
    def test_sea_level_standard_values(self):
        atmosphere = Atmos(0.0)

        self.assertAlmostEqual(atmosphere.temperature_k, 288.15)
        self.assertAlmostEqual(atmosphere.pressure_pa, 101325.0)
        self.assertAlmostEqual(atmosphere.air_density_kgpm3, 1.225, places=3)
        self.assertAlmostEqual(atmosphere.sound_speed_mps, 340.26265, places=4)

    def test_troposphere_temperature_and_pressure_decrease_with_altitude(self):
        sea_level = Atmos(0.0)
        altitude = Atmos(5000.0)

        self.assertAlmostEqual(altitude.temperature_k, 255.65)
        self.assertLess(altitude.pressure_pa, sea_level.pressure_pa)
        self.assertLess(altitude.air_density_kgpm3, sea_level.air_density_kgpm3)

    def test_mach_number(self):
        atmosphere = Atmos(0.0)

        self.assertAlmostEqual(
            atmosphere.mach_number(atmosphere.sound_speed_mps), 1.0
        )

    def test_tas_equals_cas_at_standard_sea_level(self):
        atmosphere = Atmos(0.0)
        tas = 150.0

        self.assertAlmostEqual(atmosphere.true_airspeed_to_calibrated(tas), tas)

    def test_calibrated_speed_is_lower_at_altitude_for_same_tas(self):
        tas = 200.0
        cas = Atmos(10000.0).true_airspeed_to_calibrated(tas)

        self.assertGreater(cas, 0.0)
        self.assertLess(cas, tas)

    def test_tas_to_cas_remains_finite_at_zero_speed(self):
        cas = Atmos(0.0).true_airspeed_to_calibrated(0.0)

        self.assertTrue(math.isfinite(cas))
        self.assertEqual(cas, 0.0)
