"""Time and reference frames: Julian date, GMST, TEME -> ECEF, geodetic, topocentric look angles.

TEME -> ECEF uses GMST only (equation of equinoxes and polar motion ignored).
That is accurate to well under a kilometre on the ground, which is fine for
ground tracks and pass prediction, but not for precise orbit determination.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .constants import E2_EARTH, R_EARTH


def julian_date(t: datetime) -> float:
    """Julian date (UTC) of a timezone-aware or naive-UTC datetime."""
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc).replace(tzinfo=None)
    y, m = t.year, t.month
    if m <= 2:
        y, m = y - 1, m + 12
    A = y // 100
    B = 2 - A + A // 4
    day_frac = (t.hour + (t.minute + (t.second + t.microsecond / 1e6) / 60) / 60) / 24
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + t.day + day_frac + B - 1524.5


def gmst(jd_ut1: float) -> float:
    """Greenwich mean sidereal time in radians (IAU-82 model, Vallado Eq. 3-47)."""
    T = (jd_ut1 - 2451545.0) / 36525.0
    sec = (67310.54841 + (876600 * 3600 + 8640184.812866) * T
           + 0.093104 * T**2 - 6.2e-6 * T**3)
    return np.mod(np.deg2rad(sec / 240.0), 2 * np.pi)


def teme_to_ecef(r_teme: np.ndarray, jd: float) -> np.ndarray:
    th = gmst(jd)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return R @ r_teme


def ecef_to_geodetic(r: np.ndarray) -> tuple[float, float, float]:
    """ECEF (km) -> geodetic latitude, longitude (radians) and height (km), WGS-84."""
    x, y, z = r
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2_EARTH))
    for _ in range(10):
        N = R_EARTH / np.sqrt(1 - E2_EARTH * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat_new = np.arctan2(z, p * (1 - E2_EARTH * N / (N + h)))
        if abs(lat_new - lat) < 1e-13:
            lat = lat_new
            break
        lat = lat_new
    N = R_EARTH / np.sqrt(1 - E2_EARTH * np.sin(lat) ** 2)
    h = p / np.cos(lat) - N
    return lat, lon, h


def geodetic_to_ecef(lat: float, lon: float, h: float = 0.0) -> np.ndarray:
    N = R_EARTH / np.sqrt(1 - E2_EARTH * np.sin(lat) ** 2)
    return np.array([
        (N + h) * np.cos(lat) * np.cos(lon),
        (N + h) * np.cos(lat) * np.sin(lon),
        (N * (1 - E2_EARTH) + h) * np.sin(lat),
    ])


def look_angles(r_sat_ecef: np.ndarray, lat: float, lon: float, h: float = 0.0):
    """Azimuth, elevation (radians) and range (km) of a satellite seen from a ground site."""
    rho = r_sat_ecef - geodetic_to_ecef(lat, lon, h)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    # ECEF -> local East-North-Up
    e = -so * rho[0] + co * rho[1]
    n = -sl * co * rho[0] - sl * so * rho[1] + cl * rho[2]
    u = cl * co * rho[0] + cl * so * rho[1] + sl * rho[2]
    rng = np.sqrt(e * e + n * n + u * u)
    return np.mod(np.arctan2(e, n), 2 * np.pi), np.arcsin(u / rng), rng
