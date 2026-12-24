import unittest

import numpy as np

from include.EqM import EqM


def make_eqm(**overrides):
    arguments = {
        "mass_kg": 1000.0,
        "inertia_tensor_kgm2": np.diag([100.0, 200.0, 300.0]),
        "ground_forces_and_moments_N_Nm": np.zeros(6),
        "aero_forces_and_moments_N_Nm": np.zeros(6),
        "thrust_force_and_moments_N_Nm": np.zeros(6),
    }
    arguments.update(overrides)
    return EqM(**arguments)


class EquationOfMotionTests(unittest.TestCase):
    def test_diagonal_inertia_vector_is_accepted(self):
        model = make_eqm(inertia_tensor_kgm2=[100.0, 200.0, 300.0])

        np.testing.assert_array_equal(
            model.inertia_tensor_kgm2,
            np.diag([100.0, 200.0, 300.0]),
        )

    def test_rejects_non_positive_mass(self):
        with self.assertRaisesRegex(ValueError, "mass_kg must be positive"):
            make_eqm(mass_kg=0.0)

    def test_rejects_non_symmetric_inertia(self):
        with self.assertRaisesRegex(ValueError, "must be symmetric"):
            make_eqm(inertia_tensor_kgm2=np.array([[1.0, 2.0, 0.0],
                                                    [0.0, 1.0, 0.0],
                                                    [0.0, 0.0, 1.0]]))

    def test_rejects_force_vector_with_wrong_size(self):
        with self.assertRaisesRegex(ValueError, "must contain"):
            make_eqm(ground_forces_and_moments_N_Nm=[0.0, 0.0, 0.0])

    def test_level_stationary_external_force_contains_weight(self):
        model = make_eqm()
        forces, moments, load_factor = model.External_forces_and_moments()

        np.testing.assert_allclose(forces, [[0.0], [0.0], [1000.0 * 9.80665]])
        np.testing.assert_allclose(moments, np.zeros((3, 1)))
        np.testing.assert_allclose(load_factor, [[0.0], [0.0], [1.0]])

    def test_zero_body_rates_have_zero_angular_acceleration(self):
        np.testing.assert_allclose(make_eqm().Body_Rates_dot(), np.zeros((3, 1)))
