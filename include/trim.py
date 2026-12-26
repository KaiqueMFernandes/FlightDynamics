"""Bounded trim solver for straight, symmetric flight conditions."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .EqM import EqM
from .aerodynamics import Aero, AeroState
from .config import CONFIG
from .propulsion import Propulsion


@dataclass(frozen=True)
class TrimResult:
    """Solved symmetric longitudinal steady-flight condition."""

    scenario: str
    altitude_m: float
    true_airspeed_mps: float
    alpha_deg: float
    beta_deg: float
    phi_deg: float
    theta_deg: float
    psi_deg: float
    elevator_deg: float
    aileron_deg: float
    rudder_deg: float
    throttle: float
    residuals: tuple[float, float, float]
    converged: bool
    message: str
    function_evaluations: int


class TrimSolver:
    """Solve level cruise or a steady climb at specified pitch.

    The solver varies angle of attack, elevator, and throttle. It fixes
    sideslip, bank, body rates, aileron, and rudder to zero. The three
    residuals are body-axis longitudinal acceleration, body-axis vertical
    acceleration, and pitch angular acceleration.
    """

    SCENARIOS = {"level_cruise", "pitch_specified_climb"}

    def __init__(self, config: dict = CONFIG):
        self.config = config
        self.trim_config = config.get("trim", {})
        self.aircraft = config["aircraft"]

        self.scenario = str(self.trim_config.get("scenario", "level_cruise"))
        if self.scenario not in self.SCENARIOS:
            choices = ", ".join(sorted(self.SCENARIOS))
            raise ValueError(f"trim.scenario must be one of: {choices}")

        self.altitude_m = float(self.trim_config["altitude_m"])
        self.true_airspeed_mps = float(self.trim_config["true_airspeed_mps"])
        self.heading_deg = float(self.trim_config.get("heading_deg", 0.0))
        self.pitch_angle_deg = self.trim_config.get("pitch_angle_deg")
        if self.scenario == "pitch_specified_climb":
            if self.pitch_angle_deg is None:
                raise ValueError(
                    "trim.pitch_angle_deg is required for pitch_specified_climb"
                )
            self.pitch_angle_deg = float(self.pitch_angle_deg)

        if self.true_airspeed_mps <= 0.0:
            raise ValueError("trim.true_airspeed_mps must be positive")

        self.gravity_mps2 = float(self.aircraft["g"])
        self.mean_chord_m = float(self.aircraft["c"])
        self.inertia_tensor_kgm2 = np.array([
            [self.aircraft["Ixx"], 0.0, -self.aircraft["Ixz"]],
            [0.0, self.aircraft["Iyy"], 0.0],
            [-self.aircraft["Ixz"], 0.0, self.aircraft["Izz"]],
        ])

        initial_guess = self.trim_config.get("initial_guess", {})
        self.x0 = np.array([
            float(initial_guess.get("alpha_deg", 3.0)),
            float(initial_guess.get("elevator_deg", 0.0)),
            float(initial_guess.get("throttle", 0.3)),
        ])

        bounds = self.trim_config.get("bounds", {})
        self.lower_bounds = np.array([
            float(bounds.get("alpha_deg", [-15.0, 20.0])[0]),
            float(bounds.get("elevator_deg", [-25.0, 25.0])[0]),
            float(bounds.get("throttle", [0.0, 1.0])[0]),
        ])
        self.upper_bounds = np.array([
            float(bounds.get("alpha_deg", [-15.0, 20.0])[1]),
            float(bounds.get("elevator_deg", [-25.0, 25.0])[1]),
            float(bounds.get("throttle", [0.0, 1.0])[1]),
        ])
        if np.any(self.lower_bounds >= self.upper_bounds):
            raise ValueError("Each trim lower bound must be less than its upper bound")
        if np.any(self.x0 < self.lower_bounds) or np.any(self.x0 > self.upper_bounds):
            raise ValueError("Trim initial_guess must lie within its configured bounds")

        self.residual_tolerance = float(
            self.trim_config.get("residual_tolerance", 1e-7)
        )
        self.max_function_evaluations = int(
            self.trim_config.get("max_function_evaluations", 200)
        )

    def _pitch_angle(self, alpha_deg: float) -> float:
        """Return pitch attitude for the selected flight condition."""
        if self.scenario == "level_cruise":
            # In still air, theta = alpha gives a zero flight path angle.
            return alpha_deg
        return float(self.pitch_angle_deg)

    def residuals(self, unknowns: np.ndarray) -> np.ndarray:
        """Evaluate normalized steady-flight equations at a trial point."""
        alpha_deg, elevator_deg, throttle = np.asarray(unknowns, dtype=float)
        theta_deg = self._pitch_angle(float(alpha_deg))
        euler_angles_deg = np.array([0.0, theta_deg, self.heading_deg])

        motion = EqM(
            mass_kg=float(self.aircraft["mass"]),
            inertia_tensor_kgm2=self.inertia_tensor_kgm2,
            ground_forces_and_moments_N_Nm=np.zeros(6),
            aero_forces_and_moments_N_Nm=np.zeros(6),
            thrust_force_and_moments_N_Nm=np.zeros(6),
        )

        alpha_rad = np.radians(alpha_deg)
        air_velocity_body_mps = self.true_airspeed_mps * np.array([
            np.cos(alpha_rad), 0.0, np.sin(alpha_rad),
        ])
        wind_data = self.config.get("inertial_wind", {})
        wind_inertial_mps = np.array([
            wind_data.get("W_x", 0.0),
            wind_data.get("W_y", 0.0),
            wind_data.get("W_z", 0.0),
        ], dtype=float)
        wind_body_mps = motion.Earth_2_Body(wind_inertial_mps)
        motion.set_state(
            body_velocities_mps=air_velocity_body_mps + wind_body_mps,
            body_rates_radps=np.zeros(3),
            euler_angles_deg=euler_angles_deg,
        )

        aero = Aero(altitude_m=self.altitude_m)
        aero_state = AeroState(
            true_airspeed_mps=self.true_airspeed_mps,
            alpha_deg=float(alpha_deg),
            beta_deg=0.0,
            elevator_deg=float(elevator_deg),
        )
        aero.forces_and_moments(aero_state)
        motion.aero_forces_and_moments_N_Nm = aero.corrected_moments_for_cg(
            x_cg=float(self.aircraft["x_cg_mac"])
        )
        motion.thrust_force_and_moments_N_Nm = Propulsion(
            throttle=float(throttle),
            velocity=self.true_airspeed_mps,
            altitude_m=self.altitude_m,
        ).forces_and_moments()

        acceleration_body = motion.Body_Trans_Acc()
        angular_acceleration_body = motion.Body_Rates_dot()
        
        return np.array([
            acceleration_body[0],
            acceleration_body[2],
            angular_acceleration_body[1],
        ])

    def solve(self) -> TrimResult:
        """Run bounded nonlinear least squares and return the trim point."""
        solution = least_squares(
            self.residuals,
            self.x0,
            bounds=(self.lower_bounds, self.upper_bounds),
            x_scale=np.array([5.0, 5.0, 0.5]),
            max_nfev=self.max_function_evaluations,
        )

        alpha_deg, elevator_deg, throttle = solution.x
        residuals = self.residuals(solution.x)
        converged = bool(
            solution.success
            and np.max(np.abs(residuals)) <= self.residual_tolerance
        )
        message = str(solution.message)
        if solution.success and not converged:
            message += (
                "; optimizer stopped, but the trim residual tolerance was not met"
            )

        return TrimResult(
            scenario=self.scenario,
            altitude_m=self.altitude_m,
            true_airspeed_mps=self.true_airspeed_mps,
            alpha_deg=float(alpha_deg),
            beta_deg=0.0,
            phi_deg=0.0,
            theta_deg=self._pitch_angle(float(alpha_deg)),
            psi_deg=self.heading_deg,
            elevator_deg=float(elevator_deg),
            aileron_deg=0.0,
            rudder_deg=0.0,
            throttle=float(throttle),
            residuals=tuple(float(value) for value in residuals),
            converged=converged,
            message=message,
            function_evaluations=int(solution.nfev),
        )
