#========================
# Author: Kaique Fernandes
# Library: Equation of Motion for FlightDynamics
#========================
import math as m

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]

class Utilities: 
    '''
    Class containing tools and functions to be utilized
    '''
    #def __init__(self):
    #    pass

    @staticmethod
    def Euler_Integrator(current: Vector, derivative: Vector, time_step_s: float) -> Vector:
        """Advance a value by one Euler integration step using its derivative."""
        return current + derivative * time_step_s

    @staticmethod
    def Integrator_mid(function, a: float, b: float) -> float:
        """Integrate a scalar function from a to b with the midpoint method."""
        n = 100
        delta_x = (b - a) / n
        return sum(function((i + 0.5) * delta_x + a) * delta_x for i in range(n))
