#========================
# Author: Kaique Fernandes
# Library: Atmosphere and Anenometry for FlightDynamics
#========================
import math as m

try:
    from .config import CONFIG
except ImportError:  # Also support importing atmosphere with include/ on sys.path.
    from config import CONFIG


class Atmos:
    '''
    atmosphere library defined after International Standard Atmosphere
    '''
    # International Standard Atmosphere constants and standard sea-level values.
    R = 287.0  # J/(kg K)
    k = -0.0065  # K/m
    #g = 9.80665  # m/s2
    temperature_0_K = 288.15  # K
    gamma = 1.4
    rho_0 = 1.225  # kg/m3
    pressure_0 = 101325.0  # Pa
    alt_tropo = 11000.0  # m

    def __init__(self, altitude: float | None = None):
        atmosphere_config = CONFIG.get("atmosphere", {})
        configured_altitude = atmosphere_config.get("altitude_m", 0.0)
        self.altitude = configured_altitude if altitude is None else altitude

        aircraft_config = CONFIG.get("aircraft")
        self.g = aircraft_config.get("g")

        self.temperature_k = self.temperature()
        self.pressure_pa = self.pressure()
        self.air_density_kgpm3 = self.air_density()
        self.sound_speed_mps = self.sound_speed()

    def mach_number(self, true_airspeed: float) -> float:
        return (true_airspeed/self.sound_speed_mps)

    def true_airspeed_to_calibrated(self, true_airspeed: float) -> float:

        gamma = self.gamma

        # Local Mach number
        mach = true_airspeed / self.sound_speed_mps

        # Local impact pressure (compressible dynamic pressure)
        impact_pressure = self.pressure_pa * (
            (1 + (gamma - 1) / 2 * mach**2)
            ** (gamma / (gamma - 1)) - 1
        )

        # Standard sea-level speed of sound
        a0 = m.sqrt(gamma * self.R * self.temperature_0_K)

        # Convert impact pressure to calibrated airspeed
        cas = m.sqrt(
            2 * a0**2 / (gamma - 1) * (
                (1 + impact_pressure / self.pressure_0)
                ** ((gamma - 1) / gamma) - 1
            )
        )

        return cas

    def temperature(self) -> float:
        if self.altitude <= self.alt_tropo:
            return self.temperature_0_K + self.k * self.altitude
        else:
            return self.temperature_0_K + self.k * self.alt_tropo

    def pressure(self) -> float:
        if self.altitude <= self.alt_tropo:
            return self.pressure_0 * (self.temperature_k/self.temperature_0_K) ** (-self.g / (self.R * self.k))
        else:
            pressure_11 = Atmos(self.alt_tropo).pressure_pa
            return pressure_11 * m.exp(-self.g / (self.R * self.temperature_k) * (self.altitude - self.alt_tropo))

    def sound_speed(self) -> float:
        return (self.temperature_k * self.R * self.gamma)**(1/2)
    
    def air_density(self) -> float:
        return self.pressure_pa / (self.R * self.temperature_k)


#if __name__ == "__main__":
#    print(Atmos(0.0).true_airspeed_to_calibrated(100))
