#========================
# Author: Kaique Fernandes
# Library: Aerodynamics for FlightDynamics
#========================
import math as m
from typing import Optional

import numpy as np
from numpy.typing import NDArray

try:
    from .atmosphere import Atmos
    from .config import CONFIG
except ImportError:  # Also support importing with include/ on sys.path.
    from atmosphere import Atmos
    from config import CONFIG

Vector = NDArray[np.float64]


class Aero:
    """Linear aerodynamic model using the configured stability derivatives.

    Angles and control deflections are in radians. Angular rates are in rad/s,
    and true airspeed is in m/s. Returned forces and moments use the body-axis
    order expected by :class:`EqM`: ``[Fx, Fy, Fz, Mx, My, Mz]``.

    Lift, drag, and side-force coefficients are formed in stability axes. The
    force vector is then rotated through angle of attack into body axes (x
    forward, y right, z down). Rolling, pitching, and yawing moment
    coefficients are applied about the body axes.
    """

    def __init__(self,
                 simulation_time: Optional[float] = None,
                 altitude_m: Optional[float] = None):
        aircraft = CONFIG.get("aircraft", {})
        self.aerodynamic_data = CONFIG.get("aerodynamics", {})
        self.simulation_time_s = simulation_time

        self.wing_area_m2 = self._positive_config_value(aircraft, "S")
        self.mean_chord_m = self._positive_config_value(aircraft, "c")
        self.wing_span_m = self._positive_config_value(aircraft, "b")

        self.atmosphere = Atmos(altitude_m)
        self.altitude_m = self.atmosphere.altitude
        self.density_kgpm3 = self.atmosphere.air_density_kgpm3
        self.sound_speed_mps = self.atmosphere.sound_speed_mps

        self.dynamic_pressure_pa = 0.0
        self.coefficients = {}
        self.stability_forces_N = np.zeros((3, 1))
        self.body_forces_N = np.zeros((3, 1))
        self.body_moments_Nm = np.zeros((3, 1))
        self.aero_forces_and_moments_N_Nm = np.zeros((6, 1))

    @staticmethod
    def _positive_config_value(config: dict, key: str) -> float:
        value = config.get(key)
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"aircraft.{key} must be a positive finite number")
        return float(value)

    def aerodynamic_coefficients(self,
                                 true_airspeed_mps: float,
                                 alpha_rad: float = 0.0,
                                 beta_rad: float = 0.0,
                                 alpha_dot_radps: float = 0.0,
                                 elevator_rad: float = 0.0,
                                 aileron_rad: float = 0.0,
                                 rudder_rad: float = 0.0,
                                 p_radps: float = 0.0,
                                 q_radps: float = 0.0,
                                 r_radps: float = 0.0) -> dict[str, float]:
        """Calculate ``CL``, ``CD``, ``CY``, ``Cl``, ``Cm`` and ``Cn``.

        The configured derivatives are per radian for angular inputs. Rate
        derivatives use the conventional nondimensional rates ``p*b/(2V)``,
        ``q*c/(2V)`` and ``r*b/(2V)``. ``alpha_dot_radps`` is the time
        derivative of angle of attack, in rad/s.
        """
        inputs = np.asarray([
            true_airspeed_mps, alpha_rad, beta_rad, alpha_dot_radps,
            elevator_rad, aileron_rad, rudder_rad, p_radps, q_radps, r_radps,
        ], dtype=float)
        if not np.all(np.isfinite(inputs)):
            raise ValueError("Airspeed, angles, control inputs and rates must be finite")
        if true_airspeed_mps <= 0:
            raise ValueError("true_airspeed_mps must be positive")

        c = self.aerodynamic_data
        longitudinal_rate = self.mean_chord_m / (2.0 * true_airspeed_mps)
        lateral_rate = self.wing_span_m / (2.0 * true_airspeed_mps)

        coefficients = {
            "CL": (
                c.get("CL0", 0.0)
                + c.get("CL_alpha", 0.0) * alpha_rad
                + c.get("CL_elev", 0.0) * elevator_rad
                + c.get("CL_AlphaDot", 0.0) * longitudinal_rate * alpha_dot_radps
                + c.get("CL_q", 0.0) * longitudinal_rate * q_radps
            ),
            "CD": (
                c.get("CD0", 0.0)
                + c.get("CD_alpha", 0.0) * alpha_rad
                + c.get("CD_elev", 0.0) * elevator_rad
            ),
            "CY": (
                c.get("CY_beta", 0.0) * beta_rad
                + c.get("CY_rud", 0.0) * rudder_rad
                + c.get("CY_ail", 0.0) * aileron_rad
                + c.get("CY_p", 0.0) * lateral_rate * p_radps
                + c.get("CY_r", 0.0) * lateral_rate * r_radps
            ),
            "Cl": (
                c.get("Cl_beta", 0.0) * beta_rad
                + c.get("Cl_rud", 0.0) * rudder_rad
                + c.get("Cl_ail", 0.0) * aileron_rad
                + c.get("Cl_p", 0.0) * lateral_rate * p_radps
                + c.get("Cl_r", 0.0) * lateral_rate * r_radps
            ),
            "Cm": (
                c.get("Cm0", 0.0)
                + c.get("Cm_alpha", 0.0) * alpha_rad
                + c.get("Cm_elev", 0.0) * elevator_rad
                + c.get("Cm_AlphaDot", 0.0) * longitudinal_rate * alpha_dot_radps
                + c.get("Cm_q", 0.0) * longitudinal_rate * q_radps
            ),
            "Cn": (
                c.get("Cn_beta", 0.0) * beta_rad
                + c.get("Cn_rud", 0.0) * rudder_rad
                + c.get("Cn_ail", 0.0) * aileron_rad
                + c.get("Cn_p", 0.0) * lateral_rate * p_radps
                + c.get("Cn_r", 0.0) * lateral_rate * r_radps
            ),
        }
        self.coefficients = coefficients
        return coefficients.copy()

    @staticmethod
    def stability_to_body_matrix(alpha_rad: float) -> Vector:
        """Return the rotation from stability axes to body axes about y."""
        cosine = m.cos(alpha_rad)
        sine = m.sin(alpha_rad)
        return np.array([
            [cosine, 0.0, -sine],
            [0.0, 1.0, 0.0],
            [sine, 0.0, cosine],
        ])

    def forces_and_moments(self,
                           true_airspeed_mps: float,
                           alpha_rad: float = 0.0,
                           beta_rad: float = 0.0,
                           alpha_dot_radps: float = 0.0,
                           elevator_rad: float = 0.0,
                           aileron_rad: float = 0.0,
                           rudder_rad: float = 0.0,
                           p_radps: float = 0.0,
                           q_radps: float = 0.0,
                           r_radps: float = 0.0) -> Vector:
        """Calculate aerodynamic body forces and moments as a ``(6, 1)`` array."""
        coefficients = self.aerodynamic_coefficients(
            true_airspeed_mps=true_airspeed_mps,
            alpha_rad=alpha_rad,
            beta_rad=beta_rad,
            alpha_dot_radps=alpha_dot_radps,
            elevator_rad=elevator_rad,
            aileron_rad=aileron_rad,
            rudder_rad=rudder_rad,
            p_radps=p_radps,
            q_radps=q_radps,
            r_radps=r_radps,
        )

        self.dynamic_pressure_pa = (
            0.5 * self.density_kgpm3 * true_airspeed_mps**2
        )
        qS = self.dynamic_pressure_pa * self.wing_area_m2

        # Stability-axis force signs with body z positive down: drag is -x,
        # lift is -z. Positive CY is along the positive y axis.
        self.stability_forces_N = qS * np.array([
            [-coefficients["CD"]],
            [coefficients["CY"]],
            [-coefficients["CL"]],
        ])
        stability_to_body = self.stability_to_body_matrix(alpha_rad)
        self.body_forces_N = stability_to_body @ self.stability_forces_N

        self.body_moments_Nm = qS * np.array([
            [self.wing_span_m * coefficients["Cl"]],
            [self.mean_chord_m * coefficients["Cm"]],
            [self.wing_span_m * coefficients["Cn"]],
        ])

        self.aero_forces_and_moments_N_Nm = np.vstack((
            self.body_forces_N,
            self.body_moments_Nm,
        ))
        return self.aero_forces_and_moments_N_Nm.copy()
