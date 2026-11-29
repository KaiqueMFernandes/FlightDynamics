#========================
# Author: Kaique Fernandes
# Library: Aerodynamics for FlightDynamics
#========================
import math as m

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


class Aero:
    '''
    Aerodynamics Set
    '''
    def __init__(self,
                 simulation_time: float,
                 mass_kg: float,
                 inertia_tensor_kgm2: Vector,
                 ground_forces_and_moments_N_Nm: Vector,
                 aero_forces_and_moments_N_Nm: Vector,
                 thrust_force_and_moments_N_Nm: Vector):

        self.simulation_time_s = simulation_time