import math
import unittest

import numpy as np

from include.aerodynamics import Aero, AeroState
from include.config import CONFIG


class AerodynamicsTests(unittest.TestCase):
    def setUp(self):
        self.aero = Aero(altitude_m=0.0)
        self.speed_mps = 100.0
        self.state = AeroState(true_airspeed_mps=self.speed_mps)

    def test_zero_perturbation_coefficients_match_configured_baselines(self):
        coefficients = self.aero.aerodynamic_coefficients(self.state)
        aero_data = CONFIG["aerodynamics"]

        self.assertAlmostEqual(coefficients["CL"], aero_data["CL0"])
        self.assertAlmostEqual(coefficients["CD"], aero_data["CD0"])
        self.assertAlmostEqual(coefficients["CY"], 0.0)
        self.assertAlmostEqual(coefficients["Cl"], 0.0)
        self.assertAlmostEqual(coefficients["Cm"], aero_data["Cm0"])
        self.assertAlmostEqual(coefficients["Cn"], 0.0)

    def test_angle_control_and_rate_derivatives_are_applied(self):
        alpha, beta, alpha_dot = 0.04, -0.02, 0.01
        elevator, aileron, rudder = -0.03, 0.02, 0.01
        p, q, r = 0.1, -0.05, 0.03
        coefficients = self.aero.aerodynamic_coefficients(
            AeroState(
                true_airspeed_mps=self.speed_mps,
                alpha_deg=alpha,
                beta_deg=beta,
                alpha_dot_degps=alpha_dot,
                elevator_deg=elevator,
                aileron_deg=aileron,
                rudder_deg=rudder,
                p_radps=p,
                q_radps=q,
                r_radps=r,
            )
        )
        data = CONFIG["aerodynamics"]
        longitudinal_rate = self.aero.mean_chord_m / (2 * self.speed_mps)
        lateral_rate = self.aero.wing_span_m / (2 * self.speed_mps)

        expected_cl = (
            data["CL0"] + data["CL_alpha"] * math.radians(alpha)
            + data["CL_elev"] * math.radians(elevator)
            + data["CL_AlphaDot"] * longitudinal_rate * math.radians(alpha_dot)
            + data["CL_q"] * longitudinal_rate * q
        )
        expected_cy = (
            data["CY_beta"] * math.radians(beta) + data["CY_rud"] * math.radians(rudder)
            + data["CY_ail"] * math.radians(aileron) + data["CY_p"] * lateral_rate * p
            + data["CY_r"] * lateral_rate * r
        )

        self.assertAlmostEqual(coefficients["CL"], expected_cl)
        self.assertAlmostEqual(coefficients["CY"], expected_cy)

    def test_force_and_moment_output_matches_eqm_vector_order(self):
        alpha = 5.0
        state = AeroState(true_airspeed_mps=self.speed_mps, alpha_deg=alpha)
        result = self.aero.forces_and_moments(state)
        coefficients = self.aero.coefficients
        qS = 0.5 * self.aero.density_kgpm3 * self.speed_mps**2 * self.aero.wing_area_m2

        self.assertEqual(result.shape, (6,))
        self.assertAlmostEqual(result[0], qS * (
            -coefficients["CD"] * math.cos(math.radians(alpha))
            + coefficients["CL"] * math.sin(math.radians(alpha))
        ))
        self.assertAlmostEqual(result[1], 0.0)
        self.assertAlmostEqual(result[2], qS * (
            -coefficients["CD"] * math.sin(math.radians(alpha))
            - coefficients["CL"] * math.cos(math.radians(alpha))
        ))
        self.assertAlmostEqual(
            result[4], qS * self.aero.mean_chord_m * coefficients["Cm"]
        )

    def test_rejects_nonpositive_true_airspeed(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.aero.aerodynamic_coefficients(AeroState(true_airspeed_mps=0.0))

    def test_stability_to_body_transform_is_orthogonal(self):
        transform = self.aero.stability_to_body_matrix(23.0)

        np.testing.assert_allclose(transform.T @ transform, np.eye(3), atol=1e-14)

    def test_cg_correction_uses_cached_reference_result(self):
        reference_result = self.aero.forces_and_moments(self.state)
        cg_to_reference_m = 0.25

        corrected = self.aero.corrected_moments_for_cg(cg_to_reference_m)

        np.testing.assert_allclose(corrected[:3], reference_result[:3])
        np.testing.assert_array_equal(self.aero.aero_forces_and_moments_N_Nm, corrected)

    def test_cg_correction_requires_a_calculated_reference_result(self):
        with self.assertRaisesRegex(RuntimeError, "Call forces_and_moments"):
            self.aero.corrected_moments_for_cg([0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
