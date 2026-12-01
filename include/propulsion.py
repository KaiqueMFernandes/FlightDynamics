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
    '''

    def __init__(self, throttle, velocity: Vector):
        engine_config = CONFIG.get("engine", {})

        self.nv =  engine_config.get("nv")
        self.np = engine_config.get("nrho")
        self.T_max = engine_config.get("Tmax")
        self.v_ref = engine_config.get("V_reference_mps")
        self.rho_ref = engine_config.get("rho_reference_kgpm3")
        
        self.delta_T = throttle
        self.velocity = velocity

        self.thrust_angle = engine_config.get("alfaf_deg")
        self.xf_m = engine_config.get("xf_m")
        self.zf_m = engine_config.get("zf_m")

        #self.tas_Atmos = Atmos.true_airspeed_2_calibrated(self.velocity)
        self.rho = Atmos().air_density_kgpm3

    def thrust(self) -> Vector:
        val = (self.delta_T * self.T_max * 
               (self.velocity / self.v_ref) ** self.nv * 
               (self.rho / self.rho_ref) ** self.np)

        return val

    def forces_and_moments(self) -> Vector:
        thrust = self.thrust()

        force_x = thrust * m.cos(np.deg2rad(self.thrust_angle))
        force_y = 0
        force_z = thrust * m.sin(np.deg2rad(self.thrust_angle))

        moment_x = 0
        moment_y = thrust[0] * self.zf_m - thrust[2] * self.xf_m
        moment_z = 0

        return (force_x,
                force_y,
                force_z,
                moment_x,
                moment_y,
                moment_z)
