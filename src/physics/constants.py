# Physics constants for the n-body simulation

# Gravitational constant in m^3 kg^-1 s^-2

c = 299792458  # Speed of light in m/s

mu_0 = 4 * 3.141592653589793e-7  # Vacuum permeability in H/m
epsilon_0 = 8.8541878128e-12  # Vacuum permittivity in F/m

import numpy as np

# Gravitational constant in AU^3 / (M_sun * yr^2)
# With G = 4*pi^2, a 1 M_sun star has an Earth-equivalent orbit at 1 AU with period = 1 yr
G = 4.0 * (np.pi ** 2)

# Mass conversion factors to Solar Masses (M_sun)
EARTH_MASS = 3.00273e-6
JUPITER_MASS = 9.54588e-4


# Units for the simulation
# Distance: Astronomical Units (AU)
# Mass: Solar Masses (M_sun)
# Time: Years (yr) or Days (day)

# The Gravitational Constant ($G$) in Your Chosen Units
# If time is in years:
# $$G = 4\pi^2 \approx 39.47841760435743\ \frac{\text{AU}^3}{M_\odot \cdot \text{yr}^2}$$
# (A 1 M_sun star with an object at 1 AU has an orbital period of exactly 1 yr.)
# If time is in days:
# G = k^2 \approx 0.0002959122082855911\ \frac{\text{AU}^3}{M_\odot \cdot \text{day}^2}
# (where k = 0.017202０９８９５ is the Gaussian gravitational constant).

# Conversion Factors to Store
# Jupiter Mass ($M_J$) to Solar Masses: $１　Ｍ_J \\approx ９．５４５８８ \\times１０^{-４}\\ Ｍ_\\ominus$
# Earth Mass ($M_\\oplus$) to Solar Masses: $１　Ｍ_\\oplus \\approx３．００２７３ \\times１０^{-６}\\ Ｍ_\\ominus$
# Velocity Conversion: If distances are $\text{AU}$ and time is in years, $1\ \text{AU/yr} \approx 4.74047\ \text{km/s}$ (useful when converting raw radial velocity data from the NASA Exoplanet Archive into your simulation coordinates).