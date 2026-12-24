#========================
# Author: Kaique Fernandes
# Library: Propulsion for FlightDynamics
#========================
import math as m

import numpy as np
from numpy import linalg
from numpy.typing import NDArray

Vector = NDArray[np.float64]

try:
    from .config import CONFIG
    from .atmosphere import Atmos
except ImportError:  # Also support importing atmosphere with include/ on sys.path.
    from config import CONFIG
    from atmosphere import Atmos

class Propulsion:
    '''
    Propulsion library

    Parameters
    ----------
        - throttle (float): between 0.0 and 1.0
        - velocity (float): true airspeed in m/s
    '''

    def __init__(self,
                 throttle: float,
                 velocity: float,
                 altitude_m: float | None = None):
        engine_config = CONFIG.get("engine", {})

        self.nv =  engine_config.get("nv")
        self.np = engine_config.get("nrho")
        self.T_max = engine_config.get("Tmax")
        self.v_ref = engine_config.get("V_reference_mps")
        self.rho_ref = engine_config.get("rho_reference_kgpm3")
        
        if not 0.0 <= throttle <= 1.0:
            raise ValueError("throttle must be between 0 and 1")
        if velocity < 0.0:
            raise ValueError("velocity (true airspeed) must be nonnegative")

        self.delta_T = float(throttle)
        self.velocity_mps = float(velocity)

        self.thrust_angle = engine_config.get("alfaf_deg")
        self.xf_m = engine_config.get("xf_m")
        self.zf_m = engine_config.get("zf_m")

        #self.tas_Atmos = Atmos.true_airspeed_2_calibrated(self.velocity)
        self.atmosphere = Atmos(altitude_m)
        self.rho = self.atmosphere.air_density_kgpm3

    def thrust(self):
        val = (self.delta_T * self.T_max *
               (self.velocity_mps / self.v_ref) ** self.nv *
               (self.rho / self.rho_ref) ** self.np)

        return val

    def forces_and_moments(self) -> Vector:
        thrust = self.thrust()

        angle_rad = m.radians(self.thrust_angle)
        force_body = np.array([
            [thrust * m.cos(angle_rad)],
            [0.0],
            [thrust * m.sin(angle_rad)],
        ])
        engine_arm_body = np.array([self.xf_m, 0.0, self.zf_m])
        moment_body = np.cross(engine_arm_body, force_body[:, 0]).reshape((3, 1))

        return np.vstack((force_body, moment_body))
