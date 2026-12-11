# Physics constants for the n-body simulation


c = 299792458 


import numpy as np

# Gravitational constant in AU^3 / (M_sun * yr^2)
# With G = 4*pi^2, Earth has orbit at 1 AU with orbital period = 1 year and Sun has mass = 1 M_sun

G = 4.0 * (np.pi ** 2)

# Solar masses of system bodies (M_sun)

EARTH_MASS = 3.00273e-6
JUPITER_MASS = 9.54588e-4

DEFAULT_SOFTENING = 1e-9

# Conversion factor from AU/yr to meters per second (m/s)
AU_PER_YR_TO_M_PER_S = 1.495978707e11 / (365.25 * 86400.0)

EARTH_DISTANCE_AU = 1.0

V_CIRCULAR = np.sqrt(G / EARTH_DISTANCE_AU)  # AU/yr