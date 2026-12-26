"""Trim solvers for steady aircraft operating points."""

from dataclasses import dataclass

import numpy as np

from .EqM import EqM
from .aerodynamics import Aero, AeroState
from .config import CONFIG
from .propulsion import Propulsion


@dataclass(frozen=True)
class TrimResult:
    """Solved symmetric longitudinal steady-flight condition."""

    altitude_m: float
    true_airspeed_mps: float
    alpha_deg: float
    beta_deg: float
    phi_deg: float
    theta_deg: float
    psi_deg: float
    flight_path_angle_deg: float
    elevator_deg: float
    aileron_deg: float
    rudder_deg: float
    throttle: float
    residuals: tuple[float, float, float]
    converged: bool
    message: str
    function_evaluations: int


class TrimSolver:
    """Solve straight, symmetric trim using bounded damped Newton-Raphson.

    The unknown vector is ``[alpha_deg, elevator_deg, throttle]``. Sideslip,
    bank, angular rates, aileron and rudder are fixed at zero for this first
    trim mode. The equations enforce zero forward acceleration, zero vertical
    acceleration and zero pitch angular acceleration.
    """

    def __init__(self, config: dict = CONFIG):
        self.config = config
        self.trim_config = config.get("trim", {})
        self.aircraft = config["aircraft"]
        self.engine = config["engine"]

        self.altitude_m = float(self.trim_config["altitude_m"])
        self.true_airspeed_mps = float(self.trim_config["true_airspeed_mps"])
        self.pitch_angle_deg = self.trim_config.get("pitch_angle_deg")
        self.heading_deg = float(self.trim_config.get("heading_deg", 0.0))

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
            float(initial_guess.get("throttle", 0.3))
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
        self.max_iterations = int(
            self.trim_config.get("max_iterations", 50)
        )

    def residuals(self, unknowns: np.ndarray) -> np.ndarray:
        """Evaluate normalized steady-flight equations for one trial point."""
        alpha_deg, elevator_deg, throttle = np.asarray(unknowns, dtype=float)
        theta_deg = (
            float(self.pitch_angle_deg)
            if self.pitch_angle_deg is not None
            else alpha_deg
        )
        euler_angles_deg = np.array([0.0, theta_deg, self.heading_deg])

        motion = EqM(
            mass_kg=float(self.aircraft["mass"]),
            inertia_tensor_kgm2=self.inertia_tensor_kgm2,
            ground_forces_and_moments_N_Nm=np.zeros(6),
            aero_forces_and_moments_N_Nm=np.zeros(6),
            thrust_force_and_moments_N_Nm=np.zeros(6),
        )

        # Construct a trial state in EqM. Its constructor remains the single
        # source of the state layout and initial zero-valued state.
        #trial_euler = euler_angles_deg.reshape(3)
        motion.set_state(
            body_velocities_mps=np.zeros(3),
            body_rates_radps=np.zeros(3),
            euler_angles_deg=euler_angles_deg,
        )

        alpha_rad = np.radians(alpha_deg)
        air_velocity_body_mps = np.array([
            self.true_airspeed_mps * np.cos(alpha_rad),
            0.0,
            self.true_airspeed_mps * np.sin(alpha_rad),
        ])
        wind_data = self.config.get("inertial_wind", {})
        wind_inertial_mps = np.array([
            wind_data.get("W_x", 0.0),
            wind_data.get("W_y", 0.0),
            wind_data.get("W_z", 0.0),
        ], dtype=float)
        wind_body_mps = motion.Earth_2_Body(wind_inertial_mps)
        ground_velocity_body_mps = air_velocity_body_mps + wind_body_mps
        motion.set_state(
            body_velocities_mps=ground_velocity_body_mps,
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

        # Normalize translational acceleration by g and angular acceleration
        # by its characteristic scale g / mean chord.
        return np.array([
            acceleration_body[0] / self.gravity_mps2,
            acceleration_body[2] / self.gravity_mps2,
            angular_acceleration_body[1] * self.mean_chord_m / self.gravity_mps2,
        ])

    def solve(self) -> TrimResult:
        """Solve for angle of attack, elevator, and throttle."""
        variable_scales = np.array([5.0, 5.0, 0.5])
        finite_difference_fraction = 1e-4
        x = self.x0.copy()
        residuals = self.residuals(x)
        function_evaluations = 1
        converged = self._within_tolerance(residuals)
        message = "Initial guess satisfies the trim residual tolerance" if converged else ""
        iterations = 0

        for iteration in range(1, self.max_iterations + 1):
            if converged:
                break

            jacobian = np.zeros((residuals.size, x.size))
            for column in range(x.size):
                delta = finite_difference_fraction * variable_scales[column]
                x_plus = x.copy()
                x_minus = x.copy()
                x_plus[column] = min(x[column] + delta, self.upper_bounds[column])
                x_minus[column] = max(x[column] - delta, self.lower_bounds[column])
                interval = x_plus[column] - x_minus[column]
                if interval <= 0.0:
                    message = "Unable to estimate Jacobian at the configured bounds"
                    break
                residual_plus = self.residuals(x_plus)
                residual_minus = self.residuals(x_minus)
                function_evaluations += 2
                jacobian[:, column] = (
                    (residual_plus - residual_minus)
                    / interval
                    * variable_scales[column]
                )
            else:
                try:
                    scaled_step = np.linalg.solve(jacobian, -residuals)
                except np.linalg.LinAlgError:
                    scaled_step = np.linalg.lstsq(jacobian, -residuals, rcond=None)[0]

                accepted = False
                damping = 1.0
                current_norm = float(np.linalg.norm(residuals))
                while damping >= 1.0 / 128.0:
                    candidate = np.clip(
                        x + damping * variable_scales * scaled_step,
                        self.lower_bounds,
                        self.upper_bounds,
                    )
                    candidate_residuals = self.residuals(candidate)
                    function_evaluations += 1
                    if np.linalg.norm(candidate_residuals) < current_norm:
                        x = candidate
                        residuals = candidate_residuals
                        iterations = iteration
                        accepted = True
                        break
                    damping *= 0.5

                if not accepted:
                    message = "Damped Newton step could not reduce the trim residual"
                    break
                converged = self._within_tolerance(residuals)

        if not converged and not message:
            message = f"Newton-Raphson reached the iteration limit ({self.max_iterations})"
        elif converged and not message:
            message = f"Converged after {iterations} Newton-Raphson iterations"

        alpha_deg, elevator_deg, throttle = x
        theta_deg = (
            float(self.pitch_angle_deg)
            if self.pitch_angle_deg is not None
            else alpha_deg + self.flight_path_angle_deg
        )

        return TrimResult(
            altitude_m=self.altitude_m,
            true_airspeed_mps=self.true_airspeed_mps,
            alpha_deg=float(alpha_deg),
            beta_deg=0.0,
            phi_deg=0.0,
            theta_deg=float(theta_deg),
            psi_deg=self.heading_deg,
            flight_path_angle_deg=float(theta_deg - alpha_deg),
            elevator_deg=float(elevator_deg),
            aileron_deg=0.0,
            rudder_deg=0.0,
            throttle=float(throttle),
            residuals=tuple(float(value) for value in residuals),
            converged=converged,
            message=message,
            function_evaluations=function_evaluations,
        )

    def _within_tolerance(self, residuals: np.ndarray) -> bool:
        return bool(np.max(np.abs(residuals)) <= self.residual_tolerance)
