"""Physical constants (WGS-84 / EGM-96 values). Units: km, s, rad."""

MU = 398600.4418          # Earth gravitational parameter, km^3/s^2
R_EARTH = 6378.137        # equatorial radius, km
J2 = 1.08262668e-3        # second zonal harmonic (oblateness)
F_EARTH = 1 / 298.257223563  # flattening
E2_EARTH = F_EARTH * (2 - F_EARTH)  # first eccentricity squared
OMEGA_EARTH = 7.292115e-5  # Earth rotation rate, rad/s
SECONDS_PER_DAY = 86400.0
