#========================
# Author: Kaique Fernandes
# Library: Equation of Motion for FlightDynamics
#========================
import math as m

import numpy as np
from numpy import linalg
from numpy.typing import NDArray

Vector = NDArray[np.float64]

try:
    from .config import CONFIG
except ImportError:  # Also support importing atmosphere with include/ on sys.path.
    from config import CONFIG

class EqM:
    '''
    Equation of Motions Set
    '''
    def __init__(self,
                 mass_kg: float,
                 inertia_tensor_kgm2: Vector,
                 ground_forces_and_moments_N_Nm: Vector,
                 aero_forces_and_moments_N_Nm: Vector,
                 thrust_force_and_moments_N_Nm: Vector):

        #self.g_mps2 = 9.80665
        aircraft_config = CONFIG.get("aircraft")
        self.g_mps2 = aircraft_config.get("g")
        if mass_kg <= 0:
            raise ValueError("mass_kg must be positive")
        self.mass_kg = mass_kg
        self.weight_N = np.array([0.0, 0.0, self.mass_kg * self.g_mps2])

        inertia_tensor = np.asarray(inertia_tensor_kgm2, dtype=float)
        if inertia_tensor.shape != (3, 3):
            raise ValueError("inertia_tensor_kgm2 must contain three principal moments or be a 3x3 tensor")
        if not np.allclose(inertia_tensor, inertia_tensor.T):
            raise ValueError("inertia_tensor_kgm2 must be symmetric")
        if np.any(np.linalg.eigvalsh(inertia_tensor) <= 0):
            raise ValueError("inertia_tensor_kgm2 must be positive definite")
        self.inertia_tensor_kgm2 = inertia_tensor

        self.ground_forces_and_moments_N_Nm = self._force_moment_vector(ground_forces_and_moments_N_Nm)
        self.aero_forces_and_moments_N_Nm = self._force_moment_vector(aero_forces_and_moments_N_Nm)
        self.thrust_force_and_moments_N_Nm = self._force_moment_vector(thrust_force_and_moments_N_Nm)

        self.p_radps = 0.0
        self.q_radps = 0.0
        self.r_radps = 0.0
        self.body_rates_radps = np.array([self.p_radps, self.q_radps, self.r_radps])

        self.u_mps = 0.0
        self.v_mps = 0.0
        self.w_mps = 0.0
        self.body_velocities_mps = np.array([self.u_mps, self.v_mps, self.w_mps])

        self.theta_deg = 0.0
        self.psi_deg = 0.0
        self.phi_deg = 0.0
        # Euler angle order is roll (phi), pitch (theta), yaw (psi).
        self.euler_angles_deg = np.array([self.phi_deg, self.theta_deg, self.psi_deg])

        self.x_m = 0.0
        self.y_m = 0.0
        self.z_m = 0.0
        self.position_m = np.array([self.x_m, self.y_m, self.z_m])

    def set_state(self,
                  body_velocities_mps: Vector,
                  body_rates_radps: Vector,
                  euler_angles_deg: Vector,
                  position_m: Vector | None = None) -> None:
        """Set the current aircraft state using the public units of this model."""
        self.body_velocities_mps = self._three_vector(
            body_velocities_mps, "body_velocities_mps"
        )
        self.body_rates_radps = self._three_vector(body_rates_radps, "body_rates_radps")
        self.euler_angles_deg = self._three_vector(euler_angles_deg, "euler_angles_deg")
        self.phi_deg, self.theta_deg, self.psi_deg = self.euler_angles_deg

        if position_m is not None:
            self.position_m = self._three_vector(position_m, "position_m")
            self.x_m, self.y_m, self.z_m = self.position_m

        self.p_radps, self.q_radps, self.r_radps = self.body_rates_radps
        self.u_mps, self.v_mps, self.w_mps = self.body_velocities_mps

    @staticmethod
    def _three_vector(values: Vector, name: str) -> Vector:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if vector.size != 3 or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain three finite values")
        return vector.reshape((3,))

    @staticmethod
    def _force_moment_vector(values: Vector) -> Vector:
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != 6:
            raise ValueError("force and moment inputs must contain [Fx, Fy, Fz, Mx, My, Mz]")
        return values.reshape((6,))

    def External_forces_and_moments(self) -> tuple[Vector, Vector, Vector]:
        # Weight is defined in Earth NED axes; rotate it into body axes before summing.
        self.weight_N_body = self.Earth_2_Body(self.weight_N)
        self.external_forces_N_body = (
            self.weight_N_body
            + self.ground_forces_and_moments_N_Nm[:3]
            + self.aero_forces_and_moments_N_Nm[:3]
            + self.thrust_force_and_moments_N_Nm[:3]
        )
        self.external_moments_Nm_body = (
            self.ground_forces_and_moments_N_Nm[3:]
            + self.aero_forces_and_moments_N_Nm[3:]
            + self.thrust_force_and_moments_N_Nm[3:]
        )
        return (
            self.external_forces_N_body,
            self.external_moments_Nm_body,
            self.Load_Factor(),
        )

    def Load_Factor(self) -> Vector:
        # Body axes use x forward, y right, z down. Load factor is expressed in g.
        return self.external_forces_N_body / (self.mass_kg * self.g_mps2)

    def Body_Rates_dot(self) -> Vector:
        """Return body angular acceleration [p_dot, q_dot, r_dot] in rad/s²."""
        moments = self.External_forces_and_moments()[:3]
        rates = self.body_rates_radps
        angular_momentum = (self.inertia_tensor_kgm2 @ self.body_rates_radps)
        gyroscopic_moment = np.cross(rates, angular_momentum)
        return np.linalg.solve(self.inertia_tensor_kgm2, moments - gyroscopic_moment)

    def Body_Trans_Acc(self) -> Vector:
        """Return body translational acceleration [u_dot, v_dot, w_dot] in m/s²."""
        forces = self.External_forces_and_moments()[0]
        rotational_term = np.cross(
            self.body_rates_radps, self.body_velocities_mps
        )
        return forces / self.mass_kg - rotational_term

    #def Aero_Velocity(self, inertial_wind: Vector) -> Vector:
    def Aero_Velocity(self, inertial_wind_mps: Vector) -> Vector:
        """Return aircraft velocity relative to the air in body axes (m/s)."""
        wind_inertial = np.asarray(inertial_wind_mps, dtype=float).reshape((3, 1))
        wind_body = self.Earth_2_Body(wind_inertial)
        return self.body_velocities_mps - wind_body

    def Aero_Angles(self, airspeed: Vector) -> tuple[float, float]:
        '''
        Calculates the angle of attack and sideslip angle.

        Parameters
        ----------
        airspeed : Vector
            Airspeed vector expressed in the wind frame [m/s].

        Returns
        -------
        tuple[float, float]
            - alpha : Angle of attack [deg].
            - beta : Sideslip angle [deg].
        '''

        velocity = np.asarray(airspeed, dtype=float).reshape(3)
        u_airspeed, v_airspeed, w_airspeed = velocity
        speed = np.linalg.norm(velocity)
        if speed <= 0.0:
            raise ValueError("airspeed must be positive to calculate aerodynamic angles")

        angle_of_attack_deg = m.degrees(m.atan2(w_airspeed, u_airspeed))
        sideslip_angle_deg = m.degrees(
            m.asin(float(np.clip(v_airspeed / speed, -1.0, 1.0)))
        )
        return angle_of_attack_deg, sideslip_angle_deg

    def Inertial_Data(self) -> Vector:
        """Return body velocity expressed in Earth NED axes (m/s)."""

        #self.inertial_velocity_mps = self.Body_2_Earth(self.Body_Velocities())
        #
        #x_m = self.Integrator(self.x_m, self.inertial_velocity_mps)[0]
        #y_m = self.Integrator(self.y_m, self.inertial_velocity_mps)[1]
        #z_m = self.Integrator(self.z_m, self.inertial_velocity_mps)[2]

        #iterated_position = np.array([[x_m],
        #                            [y_m],
        #                            [z_m]])

        #return iterated_position
        self.inertial_velocity_mps = self.Body_2_Earth(self.body_velocities_mps)
        return self.inertial_velocity_mps

    def Trajectory_Data(self) -> tuple[float, float, float]:
        """Update and return horizontal speed, flight path angle, and track angle."""

        velocity = self.Body_2_Earth(self.body_velocities_mps)[:, 0]
        self.ground_speed_mps = (velocity[0]**2 + velocity[1]**2)**0.5
        self.gamma_deg = m.degrees(m.atan2(-velocity[2], self.ground_speed_mps))
        self.track_angle_deg = m.degrees(m.atan2(velocity[1], velocity[0]))

        return self.ground_speed_mps, self.gamma_deg, self.track_angle_deg

    def Euler_Rates(self) -> Vector:
        """Return Euler angle rates [phi_dot, theta_dot, psi_dot] in deg/s."""
        p, q, r = self.body_rates_radps[:, 0]
        phi = m.radians(self.phi_deg)
        theta = m.radians(self.theta_deg)
        cos_theta = m.cos(theta)
        if abs(cos_theta) < 1e-8:
            raise ValueError("Euler angle rates are singular when pitch is ±90 degrees")

        phi_dot = p + q * m.sin(phi) * m.tan(theta) + r * m.cos(phi) * m.tan(theta)
        theta_dot = q * m.cos(phi) - r * m.sin(phi)
        psi_dot = (q * m.sin(phi) + r * m.cos(phi)) / cos_theta
        return np.degrees(np.array([[phi_dot], [theta_dot], [psi_dot]]))

    def Body_2_Earth(self, matrix: Vector) -> Vector:
        """Rotate a vector from body axes to Earth NED axes."""
        vector = np.asarray(matrix, dtype=float).reshape(-1)
    
        if vector.shape != (3,):
            raise ValueError(f"Expected a 3D vector, got shape {vector.shape}")
    
        return self._body_to_earth_matrix() @ vector

    def Earth_2_Body(self, matrix: Vector) -> Vector:
        """Rotate a vector from Earth NED axes to body axes."""
        vector = np.asarray(matrix, dtype=float).reshape(-1)

        if vector.shape != (3,):
            raise ValueError(f"Expected a 3D vector, got shape {vector.shape}")

        return self._body_to_earth_matrix().T @ vector

    def _body_to_earth_matrix(self) -> Vector:
        phi = m.radians(self.phi_deg)
        psi = m.radians(self.psi_deg)
        theta = m.radians(self.theta_deg)

        c = m.cos
        s = m.sin
        L_B_E = np.array([
            [c(theta) * c(psi), s(phi) * s(theta) * c(psi) - c(phi) * s(psi), c(phi) * s(theta) * c(psi) + s(phi) * s(psi)],
            [c(theta) * s(psi), c(phi) * c(psi) + s(phi) * s(theta) * s(psi), -s(phi) * c(psi) + c(phi) * s(theta) * s(psi)],
            [-s(theta), s(phi) * c(theta), c(phi) * c(theta)],
        ])
        return L_B_E
