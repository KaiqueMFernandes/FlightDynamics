"""Time-domain simulation initialized from a trim solution."""

import csv
from pathlib import Path

import numpy as np

from .EqM import EqM
from .aerodynamics import Aero, AeroState
from .config import CONFIG, TRIM
from .propulsion import Propulsion
from .utilities import Utilities


class TimeSim:
    """Integrate the aircraft equations of motion from the trimmed state."""

    def __init__(self, trim: dict = TRIM, config: dict = CONFIG):
        self.config = config
        self.trimmed = trim.get("trim", trim)
        self.aircraft = config["aircraft"]

        required_trim_values = (
            "altitude_m", "true_airspeed_mps", "alpha_deg", "beta_deg",
            "phi_deg", "theta_deg", "psi_deg", "elevator_deg",
            "aileron_deg", "rudder_deg", "throttle",
        )
        missing = [key for key in required_trim_values if key not in self.trimmed]
        if missing:
            raise ValueError(f"Trim results are missing required values: {missing}")

        self.altitude_m = float(self.trimmed["altitude_m"])
        self.true_airspeed_mps = float(self.trimmed["true_airspeed_mps"])
        self.alpha_deg = float(self.trimmed["alpha_deg"])
        self.beta_deg = float(self.trimmed["beta_deg"])
        self.euler_angles_deg = np.array([
            float(self.trimmed["phi_deg"]),
            float(self.trimmed["theta_deg"]),
            float(self.trimmed["psi_deg"]),
        ])
        self.elevator_deg = float(self.trimmed["elevator_deg"])
        self.aileron_deg = float(self.trimmed["aileron_deg"])
        self.rudder_deg = float(self.trimmed["rudder_deg"])
        self.throttle = float(self.trimmed["throttle"])

        self.trim_controls = np.array([
            self.elevator_deg,
            self.aileron_deg,
            self.rudder_deg,
            self.throttle,
        ])

        if self.true_airspeed_mps <= 0.0:
            raise ValueError("Trim true_airspeed_mps must be positive")
        if not 0.0 <= self.throttle <= 1.0:
            raise ValueError("Trim throttle must be between 0 and 1")

        simulation = config.get("simulation", {})
        self.time_step_s = float(simulation.get("time_step", 0.01))
        self.simulation_time_s = float(simulation.get("simulation_time", 10.0))
        if self.time_step_s <= 0.0 or self.simulation_time_s < 0.0:
            raise ValueError("Simulation time_step must be positive and duration nonnegative")
        self.control_times_s, self.control_deltas = self._load_control_schedule(
            simulation.get("control_input_file")
        )

        self.gravity_mps2 = float(self.aircraft["g"])
        self.inertia_tensor_kgm2 = np.array([
            [self.aircraft["Ixx"], 0.0, -self.aircraft["Ixz"]],
            [0.0, self.aircraft["Iyy"], 0.0],
            [-self.aircraft["Ixz"], 0.0, self.aircraft["Izz"]],
        ])

        self.wind_inertial_mps = np.array([
            config.get("inertial_wind", {}).get("W_x", 0.0),
            config.get("inertial_wind", {}).get("W_y", 0.0),
            config.get("inertial_wind", {}).get("W_z", 0.0),
        ], dtype=float)

        self.motion = EqM(
            mass_kg=float(self.aircraft["mass"]),
            inertia_tensor_kgm2=self.inertia_tensor_kgm2,
            ground_forces_and_moments_N_Nm=np.zeros(6),
            aero_forces_and_moments_N_Nm=np.zeros(6),
            thrust_force_and_moments_N_Nm=np.zeros(6),
        )

        alpha_rad = np.radians(self.alpha_deg)
        beta_rad = np.radians(self.beta_deg)
        air_velocity_body_mps = self.true_airspeed_mps * np.array([
            np.cos(alpha_rad) * np.cos(beta_rad),
            np.sin(beta_rad),
            np.sin(alpha_rad) * np.cos(beta_rad),
        ])
        self.body_rates_radps = np.zeros(3)
        self.position_m = np.array([0.0, 0.0, -self.altitude_m])
        self.motion.set_state(
            body_velocities_mps=np.zeros(3),
            body_rates_radps=self.body_rates_radps,
            euler_angles_deg=self.euler_angles_deg,
            position_m=self.position_m,
        )
        wind_body_mps = self.motion.Earth_2_Body(self.wind_inertial_mps)
        self.body_velocities_mps = air_velocity_body_mps + wind_body_mps
        self.motion.set_state(
            body_velocities_mps=self.body_velocities_mps,
            body_rates_radps=self.body_rates_radps,
            euler_angles_deg=self.euler_angles_deg,
            position_m=self.position_m,
        )

        self.history: dict[str, list] = {}

    def _load_control_schedule(self, filename: str) -> tuple[np.ndarray, np.ndarray]:
        """Load sparse, zero-order-hold changes from trim controls."""
        columns = (
            "elevator_delta_deg",
            "aileron_delta_deg",
            "rudder_delta_deg",
            "throttle_delta",
        )
        if filename is None:
            return np.array([0.0]), np.zeros((1, len(columns)))

        input_path = Path(filename)
        if not input_path.is_absolute():
            input_path = Path(__file__).resolve().parent.parent / input_path

        times = []
        deltas = []
        with input_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None or "time_s" not in reader.fieldnames:
                raise ValueError(f"Control input CSV {input_path} must have a time_s column")
            for row in reader:
                if not row.get("time_s", "").strip():
                    continue
                times.append(float(row["time_s"]))
                deltas.append([
                    float(row.get(column) or 0.0) for column in columns
                ])

        if not times:
            raise ValueError(f"Control input CSV {input_path} has no schedule rows")
        control_times_s = np.asarray(times, dtype=float)
        control_deltas = np.asarray(deltas, dtype=float)
        if not np.all(np.isfinite(control_times_s)) or not np.all(np.isfinite(control_deltas)):
            raise ValueError("Control input times and values must be finite")
        if control_times_s[0] < 0.0 or np.any(np.diff(control_times_s) <= 0.0):
            raise ValueError("Control input times must be nonnegative and strictly increasing")
        if control_times_s[0] == 0.0 and not np.allclose(control_deltas[0], 0.0):
            raise ValueError("Control deltas at time zero must be zero to preserve trim")
        return control_times_s, control_deltas

    def _apply_control_schedule(self, time_s: float) -> None:
        """Apply the latest command row at or before the current time."""
        index = int(np.searchsorted(self.control_times_s, time_s, side="right") - 1)
        delta = self.control_deltas[index] if index >= 0 else np.zeros(4)
        elevator, aileron, rudder, throttle = self.trim_controls + delta
        if not 0.0 <= throttle <= 1.0:
            raise ValueError(f"Commanded throttle at t={time_s:.3f} s is outside [0, 1]")
        self.elevator_deg = float(elevator)
        self.aileron_deg = float(aileron)
        self.rudder_deg = float(rudder)
        self.throttle = float(throttle)

    def _evaluate_forces(self, alpha_dot_degps: float) -> tuple[np.ndarray, np.ndarray]:
        """Refresh aerodynamic and propulsion loads for the current state."""
        air_velocity_body_mps = self.motion.Aero_Velocity(self.wind_inertial_mps)
        true_airspeed_mps = float(np.linalg.norm(air_velocity_body_mps))
        alpha_deg, beta_deg = self.motion.Aero_Angles(air_velocity_body_mps)
        self.alpha_deg = alpha_deg
        self.beta_deg = beta_deg

        aero = Aero(altitude_m=max(0.0, -float(self.motion.position_m[2])))
        aero_state = AeroState(
            true_airspeed_mps=true_airspeed_mps,
            alpha_deg=alpha_deg,
            beta_deg=beta_deg,
            alpha_dot_degps=alpha_dot_degps,
            elevator_deg=self.elevator_deg,
            aileron_deg=self.aileron_deg,
            rudder_deg=self.rudder_deg,
            p_radps=float(self.motion.body_rates_radps[0]),
            q_radps=float(self.motion.body_rates_radps[1]),
            r_radps=float(self.motion.body_rates_radps[2]),
        )
        aero.forces_and_moments(aero_state)
        aero_loads = aero.corrected_moments_for_cg(
            x_cg=float(self.aircraft["x_cg_mac"])
        )
        propulsion_loads = Propulsion(
            throttle=self.throttle,
            velocity=true_airspeed_mps,
            altitude_m=aero.altitude_m,
        ).forces_and_moments()

        self.motion.aero_forces_and_moments_N_Nm = aero_loads
        self.motion.thrust_force_and_moments_N_Nm = propulsion_loads
        return aero_loads, propulsion_loads

    def run_sim(self) -> dict[str, np.ndarray]:
        """Run explicit Euler integration and return the sampled history.

        The first history row is the trim initial condition at ``t=0``. Trim
        controls are held fixed during this open-loop simulation.
        """
        history = {
            "time_s": [],
            "position_m": [],
            "altitude_m": [],
            "body_velocities_mps": [],
            "body_rates_radps": [],
            "euler_angles_deg": [],
            "alpha_deg": [],
            "beta_deg": [],
            "elevator_deg": [],
            "aileron_deg": [],
            "rudder_deg": [],
            "throttle": [],
            "aero_forces_and_moments_N_Nm": [],
            "thrust_force_and_moments_N_Nm": [],
        }

        time_s = 0.0
        step_index = 0
        previous_alpha_deg = self.alpha_deg
        previous_step_s = self.time_step_s
        while True:
            self._apply_control_schedule(time_s)
            air_velocity_body_mps = self.motion.Aero_Velocity(self.wind_inertial_mps)
            current_alpha_deg, _ = self.motion.Aero_Angles(air_velocity_body_mps)
            if time_s <= 0.0:
                alpha_dot_degps = 0.0
            else:
                alpha_dot_degps = (
                    current_alpha_deg - previous_alpha_deg
                ) / previous_step_s

            aero_loads, propulsion_loads = self._evaluate_forces(alpha_dot_degps)
            history["time_s"].append(time_s)
            history["position_m"].append(self.motion.position_m.copy())
            history["altitude_m"].append(-float(self.motion.position_m[2]))
            history["body_velocities_mps"].append(self.motion.body_velocities_mps.copy())
            history["body_rates_radps"].append(self.motion.body_rates_radps.copy())
            history["euler_angles_deg"].append(self.motion.euler_angles_deg.copy())
            history["alpha_deg"].append(self.alpha_deg)
            history["beta_deg"].append(self.beta_deg)
            history["elevator_deg"].append(self.elevator_deg)
            history["aileron_deg"].append(self.aileron_deg)
            history["rudder_deg"].append(self.rudder_deg)
            history["throttle"].append(self.throttle)
            history["aero_forces_and_moments_N_Nm"].append(aero_loads.copy())
            history["thrust_force_and_moments_N_Nm"].append(propulsion_loads.copy())

            remaining_s = self.simulation_time_s - time_s
            time_tolerance_s = 1e-12 * max(1.0, self.simulation_time_s)
            if remaining_s <= time_tolerance_s:
                break
            step_s = min(self.time_step_s, remaining_s)
            previous_alpha_deg = current_alpha_deg

            body_acceleration_mps2 = self.motion.Body_Trans_Acc()
            body_angular_acceleration_radps2 = self.motion.Body_Rates_dot()
            euler_rates_degps = np.asarray(self.motion.Euler_Rates()).reshape(3)
            inertial_velocity_mps = self.motion.Inertial_Data()

            next_body_velocities_mps = Utilities.Euler_Integrator(
                self.motion.body_velocities_mps,
                body_acceleration_mps2,
                step_s,
            )
            next_body_rates_radps = Utilities.Euler_Integrator(
                self.motion.body_rates_radps,
                body_angular_acceleration_radps2,
                step_s,
            )
            next_euler_angles_deg = Utilities.Euler_Integrator(
                self.motion.euler_angles_deg,
                euler_rates_degps,
                step_s,
            )
            next_position_m = Utilities.Euler_Integrator(
                self.motion.position_m,
                inertial_velocity_mps,
                step_s,
            )

            self.motion.set_state(
                body_velocities_mps=next_body_velocities_mps,
                body_rates_radps=next_body_rates_radps,
                euler_angles_deg=next_euler_angles_deg,
                position_m=next_position_m,
            )
            step_index += 1
            time_s = min(step_index * self.time_step_s, self.simulation_time_s)
            previous_step_s = step_s

        self.history = {
            key: np.asarray(values, dtype=float) for key, values in history.items()
        }
        return self.history
