#========================
# Author: Kaique Fernandes
# Library: Aerodynamics for FlightDynamics
#========================
import math as m
from dataclasses import dataclass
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


@dataclass(frozen=True)
class AeroState:
    """Flight condition and control inputs for one aerodynamic calculation.

    Angles and control deflections are in degrees; angular rates p, q, and r
    are in rad/s.
    """

    true_airspeed_mps: float
    alpha_deg: float = 0.0
    beta_deg: float = 0.0
    alpha_dot_degps: float = 0.0
    elevator_deg: float = 0.0
    aileron_deg: float = 0.0
    rudder_deg: float = 0.0
    p_radps: float = 0.0
    q_radps: float = 0.0
    r_radps: float = 0.0


class Aero:
    """Linear aerodynamic model using the configured stability derivatives.

    Angles and control deflections are in degrees. Angular rates p, q, and r
    are in rad/s, and true airspeed is in m/s. Returned forces and moments use
    the body-axis order expected by :class:`EqM`:
    ``[Fx, Fy, Fz, Mx, My, Mz]``.

    Lift, drag, and side-force coefficients are formed in stability axes. The
    force vector is then rotated through angle of attack into body axes (x
    forward, y right, z down). The stability-axis moment vector is rotated into
    body axes as well.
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
        self.y_cg = aircraft.get("y_cg")
        self.z_cg = aircraft.get("z_cg")
        self.x_cg_mac = aircraft.get("x_cg_mac")
        if self.x_cg_mac is None or not np.isfinite(self.x_cg_mac):
            raise ValueError("aircraft.x_cg_mac must be a finite fraction of mean chord")

        self.atmosphere = Atmos(altitude_m)
        self.altitude_m = self.atmosphere.altitude
        self.density_kgpm3 = self.atmosphere.air_density_kgpm3
        self.sound_speed_mps = self.atmosphere.sound_speed_mps

        self.dynamic_pressure_pa = 0.0
        self.coefficients = {}
        self.stability_forces_N = np.zeros((3, 1))
        self.body_forces_N = np.zeros((3, 1))
        self.stability_moments_Nm = np.zeros((3, 1))
        self.body_moments_Nm = np.zeros((3, 1))
        self.reference_forces_and_moments_N_Nm: Optional[Vector] = None
        # Set only after the reference-point moment has been shifted to the CG.
        self.aero_forces_and_moments_N_Nm: Optional[Vector] = None

    def _dynamic_pressure(self, true_airspeed_mps: float) -> float:
        return 0.5 * self.density_kgpm3 * true_airspeed_mps**2

    def _qS(self, true_airspeed_mps: float) -> float:
        self.dynamic_pressure_pa = self._dynamic_pressure(true_airspeed_mps)

        return self.dynamic_pressure_pa * self.wing_area_m2

    @staticmethod
    def _positive_config_value(config: dict, key: str) -> float:
        value = config.get(key)
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"aircraft.{key} must be a positive finite number")
        return float(value)

    def aerodynamic_coefficients(self, state: AeroState) -> dict[str, float]:
        """Calculate ``CL``, ``CD``, ``CY``, ``Cl``, ``Cm`` and ``Cn``.

        The configured derivatives are per radian for angular inputs. Rate
        derivatives use the conventional nondimensional rates ``p*b/(2V)``,
        ``q*c/(2V)`` and ``r*b/(2V)``. Public angles and control deflections
        are in degrees and converted to radians here. ``alpha_dot_degps`` is
        converted to rad/s before the coefficient calculation.
        """
        if not isinstance(state, AeroState):
            raise TypeError("state must be an AeroState instance")

        inputs = np.asarray(list(vars(state).values()), dtype=float)
        if not np.all(np.isfinite(inputs)):
            raise ValueError("Airspeed, angles, control inputs and rates must be finite")
        if state.true_airspeed_mps <= 0:
            raise ValueError("true_airspeed_mps must be positive")

        c = self.aerodynamic_data
        alpha_rad = m.radians(state.alpha_deg)
        beta_rad = m.radians(state.beta_deg)
        alpha_dot_radps = m.radians(state.alpha_dot_degps)
        elevator_rad = m.radians(state.elevator_deg)
        aileron_rad = m.radians(state.aileron_deg)
        rudder_rad = m.radians(state.rudder_deg)
        longitudinal_rate = self.mean_chord_m / (2.0 * state.true_airspeed_mps)
        lateral_rate = self.wing_span_m / (2.0 * state.true_airspeed_mps)

        coefficients = {
            "CL": (
                c.get("CL0", 0.0)
                + c.get("CL_alpha", 0.0) * alpha_rad
                + c.get("CL_elev", 0.0) * elevator_rad
                + c.get("CL_AlphaDot", 0.0) * longitudinal_rate * alpha_dot_radps
                + c.get("CL_q", 0.0) * longitudinal_rate * state.q_radps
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
                + c.get("CY_p", 0.0) * lateral_rate * state.p_radps
                + c.get("CY_r", 0.0) * lateral_rate * state.r_radps
            ),
            "Cl": (
                c.get("Cl_beta", 0.0) * beta_rad
                + c.get("Cl_rud", 0.0) * rudder_rad
                + c.get("Cl_ail", 0.0) * aileron_rad
                + c.get("Cl_p", 0.0) * lateral_rate * state.p_radps
                + c.get("Cl_r", 0.0) * lateral_rate * state.r_radps
            ),
            "Cm": (
                c.get("Cm0", 0.0)
                + c.get("Cm_alpha", 0.0) * alpha_rad
                + c.get("Cm_elev", 0.0) * elevator_rad
                + c.get("Cm_AlphaDot", 0.0) * longitudinal_rate * alpha_dot_radps
                + c.get("Cm_q", 0.0) * longitudinal_rate * state.q_radps
            ),
            "Cn": (
                c.get("Cn_beta", 0.0) * beta_rad
                + c.get("Cn_rud", 0.0) * rudder_rad
                + c.get("Cn_ail", 0.0) * aileron_rad
                + c.get("Cn_p", 0.0) * lateral_rate * state.p_radps
                + c.get("Cn_r", 0.0) * lateral_rate * state.r_radps
            ),
        }
        self.coefficients = coefficients
        return coefficients.copy()

    @staticmethod
    def stability_to_body_matrix(alpha_deg: float) -> Vector:
        """Return the rotation from stability axes to body axes about y."""
        alpha_rad = m.radians(alpha_deg)
        cosine = m.cos(alpha_rad)
        sine = m.sin(alpha_rad)
        return np.array([
            [cosine, 0.0, -sine],
            [0.0, 1.0, 0.0],
            [sine, 0.0, cosine],
        ])

    def forces_and_moments(self, state: AeroState) -> Vector:
        """Calculate forces and moments about the quarter-chord reference.

        This caches the uncorrected result in
        ``reference_forces_and_moments_N_Nm`` and invalidates the final CG
        result. Call :meth:`correct_moments_for_cg` to create the value for
        ``aero_forces_and_moments_N_Nm``.
        """
        coefficients = self.aerodynamic_coefficients(state)

        qS = self._qS(state.true_airspeed_mps)

        # Stability-axis force signs with body z positive down: drag is -x,
        # lift is -z. Positive CY is along the positive y axis.
        self.stability_forces_N = qS * np.array([
            [-coefficients["CD"]],
            [coefficients["CY"]],
            [-coefficients["CL"]],
        ])
        stability_to_body = self.stability_to_body_matrix(state.alpha_deg)
        self.body_forces_N = stability_to_body @ self.stability_forces_N

        self.stability_moments_N = qS * np.array([
            [self.wing_span_m * coefficients["Cl"]],
            [self.mean_chord_m * coefficients["Cm"]],
            [self.wing_span_m * coefficients["Cn"]],
        ])
        self.body_moments_Nm = stability_to_body @ self.stability_moments_N

        self.reference_forces_and_moments_N_Nm = np.vstack((
            self.body_forces_N,
            self.body_moments_Nm,
        ))
        self.aero_forces_and_moments_N_Nm = None
        return self.reference_forces_and_moments_N_Nm.copy()

    def corrected_moments_for_cg(self, x_cg: float) -> Vector:
        """
        corrects moments based on cg_reference calculated (25% cg) and forces
        """
        if self.reference_forces_and_moments_N_Nm is None:
            raise RuntimeError("Call forces_and_moments(state) before CG correction")

        #if x_cg is None:
        #    x_cg = self.x_cg_mac
        #if not np.isfinite(x_cg):
        #    raise ValueError("x_cg must be a finite fraction of mean aerodynamic chord")

        X, Y, Z = self.reference_forces_and_moments_N_Nm[:3,0]

        corrected = self.reference_forces_and_moments_N_Nm.copy()
        delta_x_cg = (x_cg - 0.25) * self.mean_chord_m

        moment_correction = np.array([
            [-Y * self.z_cg - Z * self.y_cg],
            [X * self.z_cg - Z * delta_x_cg],
            [Y * delta_x_cg + X * self.y_cg]
        ])
        corrected[3:, 0] += moment_correction
        self.aero_forces_and_moments_N_Nm = corrected
        return corrected.copy()
