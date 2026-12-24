#========================
# Author: Kaique Fernandes
# Library: Starter file for FlightDynamics
#========================
import numpy as np
from numpy.typing import NDArray

from include.EqM import EqM
from include.aerodynamics import Aero, AeroState
from include.config import CONFIG
from include.propulsion import Propulsion
from include.utilities import Utilities

Vector = NDArray[np.float64]


def main() -> dict[str, np.ndarray]:
    """Run the configured six-degree-of-freedom simulation."""
    simulation = CONFIG["simulation"]
    aircraft_data = CONFIG["aircraft"]

    if CONFIG.get("trimming", 0):
        raise NotImplementedError("Trim solving has not been implemented yet")

    inertia_tensor = np.array([
        [aircraft_data["Ixx"], 0.0, -aircraft_data["Ixz"]],
        [0.0, aircraft_data["Iyy"], 0.0],
        [-aircraft_data["Ixz"], 0.0, aircraft_data["Izz"]],
    ])

    return aircraft(
        time_step_s=float(simulation["time_step"]),
        simulation_time_s=float(simulation["simulation_time"]),
        mass_kg=float(aircraft_data["mass"]),
        inertia_tensor_kgm2=inertia_tensor,
    )


def aircraft(time_step_s: float,
             simulation_time_s: float,
             mass_kg: float,
             inertia_tensor_kgm2: Vector) -> dict[str, np.ndarray]:
    """Assemble the model and advance it using explicit Euler integration."""
    if time_step_s <= 0.0:
        raise ValueError("time_step_s must be positive")
    if simulation_time_s < 0.0:
        raise ValueError("simulation_time_s must be nonnegative")

    simulation = CONFIG["simulation"]
    aircraft_data = CONFIG["aircraft"]
    atmosphere_data = CONFIG["atmosphere"]
    wind_data = CONFIG.get("inertial_wind", {})

    controls = {
        "throttle": float(simulation.get("throttle", 0.0)),
        "elevator_deg": float(simulation.get("elevator_deg", 0.0)),
        "aileron_deg": float(simulation.get("aileron_deg", 0.0)),
        "rudder_deg": float(simulation.get("rudder_deg", 0.0)),
    }
    wind_inertial_mps = np.array([
        [wind_data.get("W_x", 0.0)],
        [wind_data.get("W_y", 0.0)],
        [wind_data.get("W_z", 0.0)],
    ])

    zeros_6 = np.zeros((6, 1))
    motion = EqM(
        mass_kg=mass_kg,
        inertia_tensor_kgm2=inertia_tensor_kgm2,
        ground_forces_and_moments_N_Nm=zeros_6,
        aero_forces_and_moments_N_Nm=zeros_6,
        thrust_force_and_moments_N_Nm=zeros_6,
    )
    motion.body_velocities_mps = np.asarray(
        simulation.get("initial_body_velocities_mps", [0.0, 0.0, 0.0]),
        dtype=float,
    ).reshape((3, 1))
    motion.body_rates_radps = np.asarray(
        simulation.get("initial_body_rates_radps", [0.0, 0.0, 0.0]),
        dtype=float,
    ).reshape((3, 1))
    motion.euler_angles_deg = np.asarray(
        simulation.get("initial_euler_angles_deg", [0.0, 0.0, 0.0]),
        dtype=float,
    ).reshape((3, 1))
    motion.phi_deg, motion.theta_deg, motion.psi_deg = motion.euler_angles_deg[:, 0]
    motion.position_m = np.asarray(
        simulation.get("initial_position_m", [0.0, 0.0, 0.0]),
        dtype=float,
    ).reshape((3, 1))
    motion.x_m, motion.y_m, motion.z_m = motion.position_m[:, 0]

    initial_altitude_m = float(atmosphere_data.get("altitude_m", 0.0))
    time_history = []
    position_history = []
    velocity_history = []
    rates_history = []
    euler_history = []
    force_moment_history = []
    previous_alpha_deg = None
    previous_alpha_time_s = None

    number_of_steps = int(np.ceil(simulation_time_s / time_step_s))
    for step in range(number_of_steps + 1):
        time_s = min(step * time_step_s, simulation_time_s)
        altitude_m = initial_altitude_m - motion.z_m

        air_velocity_body_mps = motion.Aero_Velocity(wind_inertial_mps)
        true_airspeed_mps = float(np.linalg.norm(air_velocity_body_mps))
        if true_airspeed_mps <= 0.0:
            raise ValueError("The simulation reached zero airspeed; aerodynamic angles are undefined")
        alpha_deg, beta_deg = motion.Aero_Angles(air_velocity_body_mps)
        alpha_dot_degps = 0.0
        if previous_alpha_deg is not None:
            elapsed_since_alpha_s = time_s - previous_alpha_time_s
            if elapsed_since_alpha_s > 0.0:
                alpha_dot_degps = (alpha_deg - previous_alpha_deg) / elapsed_since_alpha_s
        previous_alpha_deg = alpha_deg
        previous_alpha_time_s = time_s

        p_radps, q_radps, r_radps = motion.body_rates_radps[:, 0]
        aero_state = AeroState(
            true_airspeed_mps=true_airspeed_mps,
            alpha_deg=alpha_deg,
            beta_deg=beta_deg,
            alpha_dot_degps=alpha_dot_degps,
            elevator_deg=controls["elevator_deg"],
            aileron_deg=controls["aileron_deg"],
            rudder_deg=controls["rudder_deg"],
            p_radps=p_radps,
            q_radps=q_radps,
            r_radps=r_radps,
        )

        aero = Aero(altitude_m=altitude_m)
        aero.forces_and_moments(aero_state)
        aero_forces_and_moments = aero.corrected_moments_for_cg(aircraft_data["x_cg_mac"])
        thrust_forces_and_moments = Propulsion(
            throttle=controls["throttle"],
            velocity=true_airspeed_mps,
            altitude_m=altitude_m,
        ).forces_and_moments()

        # The initial force inputs are zero. From this point on, each block's
        # output is refreshed from the same current state before derivatives.
        motion.aero_forces_and_moments_N_Nm = aero_forces_and_moments
        motion.thrust_force_and_moments_N_Nm = thrust_forces_and_moments

        body_rates_dot = motion.Body_Rates_dot()
        body_acceleration = motion.Body_Trans_Acc()
        euler_rates_degps = motion.Euler_Rates()
        inertial_velocity_mps = motion.Inertial_Data()
        external_forces, external_moments, _ = motion.External_forces_and_moments()

        time_history.append(time_s)
        position_history.append(motion.position_m[:, 0].copy())
        velocity_history.append(motion.body_velocities_mps[:, 0].copy())
        rates_history.append(motion.body_rates_radps[:, 0].copy())
        euler_history.append(motion.euler_angles_deg[:, 0].copy())
        force_moment_history.append(np.vstack((external_forces, external_moments))[:, 0])

        remaining_time_s = simulation_time_s - time_s
        if remaining_time_s <= 0.0:
            break
        current_step_s = min(time_step_s, remaining_time_s)

        # All derivatives above use the same current state (explicit Euler).
        motion.body_rates_radps = Utilities.Euler_Integrator(
            motion.body_rates_radps, body_rates_dot, current_step_s
        )
        motion.body_velocities_mps = Utilities.Euler_Integrator(
            motion.body_velocities_mps, body_acceleration, current_step_s
        )
        motion.euler_angles_deg = Utilities.Euler_Integrator(
            motion.euler_angles_deg, euler_rates_degps, current_step_s
        )
        motion.phi_deg, motion.theta_deg, motion.psi_deg = motion.euler_angles_deg[:, 0]
        motion.position_m = Utilities.Euler_Integrator(
            motion.position_m, inertial_velocity_mps, current_step_s
        )
        motion.x_m, motion.y_m, motion.z_m = motion.position_m[:, 0]

    return {
        "time_s": np.asarray(time_history),
        "position_m": np.asarray(position_history),
        "body_velocities_mps": np.asarray(velocity_history),
        "body_rates_radps": np.asarray(rates_history),
        "euler_angles_deg": np.asarray(euler_history),
        "external_forces_and_moments": np.asarray(force_moment_history),
    }


if __name__ == "__main__":
    main()
