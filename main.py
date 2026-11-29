#========================
# Author: Kaique Fernandes
# Library: Starter file for FlightDynamics
#========================
import math as m

import numpy as np
from numpy import linalg
from numpy.typing import NDArray
from include.config import CONFIG

Vector = NDArray[np.float64]

def main():
    sim_config = CONFIG.get("simulation")
    aircraft_config = CONFIG.get("aircraft")

    if CONFIG.get("trimming"):
        trimming = True
    else:
        trimming = False

    time_step = sim_config("time_step")
    simulation_time = sim_config("simulation_time")

    Ixx = aircraft_config("Ixx")
    Iyy = aircraft_config("Iyy")
    Izz = aircraft_config("Izz")
    Ixz = aircraft_config("Ixz")
    y_cg = aircraft_config("y_cg")
    z_cg = aircraft_config("z_cg")
    g = aircraft_config("g")
    S = aircraft_config("S")
    c = aircraft_config("c")
    b = aircraft_config("b")
    mass = aircraft_config("mass")

    Inertia = np.array([Ixx, 0, -Ixz],
                       [0, Iyy, 0],
                       [-Ixz, 0, Izz])

    if trimming == False:
        pass