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
                alpha_rad=alpha,
                beta_rad=beta,
                alpha_dot_radps=alpha_dot,
                elevator_rad=elevator,
                aileron_rad=aileron,
                rudder_rad=rudder,
                p_radps=p,
                q_radps=q,
                r_radps=r,
            )
        )
        data = CONFIG["aerodynamics"]
        longitudinal_rate = self.aero.mean_chord_m / (2 * self.speed_mps)
        lateral_rate = self.aero.wing_span_m / (2 * self.speed_mps)

        expected_cl = (
            data["CL0"] + data["CL_alpha"] * alpha
            + data["CL_elev"] * elevator
            + data["CL_AlphaDot"] * longitudinal_rate * alpha_dot
            + data["CL_q"] * longitudinal_rate * q
        )
        expected_cy = (
            data["CY_beta"] * beta + data["CY_rud"] * rudder
            + data["CY_ail"] * aileron + data["CY_p"] * lateral_rate * p
            + data["CY_r"] * lateral_rate * r
        )

        self.assertAlmostEqual(coefficients["CL"], expected_cl)
        self.assertAlmostEqual(coefficients["CY"], expected_cy)

    def test_force_and_moment_output_matches_eqm_vector_order(self):
        alpha = math.radians(5.0)
        state = AeroState(true_airspeed_mps=self.speed_mps, alpha_rad=alpha)
        result = self.aero.forces_and_moments(state)
        coefficients = self.aero.coefficients
        qS = 0.5 * self.aero.density_kgpm3 * self.speed_mps**2 * self.aero.wing_area_m2

        self.assertEqual(result.shape, (6, 1))
        self.assertAlmostEqual(result[0, 0], qS * (
            -coefficients["CD"] * math.cos(alpha)
            + coefficients["CL"] * math.sin(alpha)
        ))
        self.assertAlmostEqual(result[1, 0], 0.0)
        self.assertAlmostEqual(result[2, 0], qS * (
            -coefficients["CD"] * math.sin(alpha)
            - coefficients["CL"] * math.cos(alpha)
        ))
        self.assertAlmostEqual(
            result[4, 0], qS * self.aero.mean_chord_m * coefficients["Cm"]
        )

    def test_rejects_nonpositive_true_airspeed(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            self.aero.aerodynamic_coefficients(AeroState(true_airspeed_mps=0.0))

    def test_stability_to_body_transform_is_orthogonal(self):
        transform = self.aero.stability_to_body_matrix(math.radians(23.0))

        np.testing.assert_allclose(transform.T @ transform, np.eye(3), atol=1e-14)

    def test_cg_correction_uses_cached_reference_result(self):
        reference_result = self.aero.forces_and_moments(self.state)
        cg_to_reference_m = np.array([0.25, -0.1, 0.2])

        corrected = self.aero.correct_moments_for_cg(cg_to_reference_m)

        np.testing.assert_allclose(corrected[:3], reference_result[:3])
        np.testing.assert_allclose(
            corrected[3:, 0],
            reference_result[3:, 0]
            + np.cross(cg_to_reference_m, reference_result[:3, 0]),
        )
        np.testing.assert_array_equal(self.aero.aero_forces_and_moments_N_Nm, corrected)

    def test_cg_correction_requires_a_calculated_reference_result(self):
        with self.assertRaisesRegex(RuntimeError, "Call forces_and_moments"):
            self.aero.correct_moments_for_cg([0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
