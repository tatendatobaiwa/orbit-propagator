"""Classical orbital elements <-> Cartesian state, and Kepler's equation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import MU


@dataclass(frozen=True)
class Elements:
    """Classical orbital elements. Angles in radians, a in km."""
    a: float      # semi-major axis
    e: float      # eccentricity
    i: float      # inclination
    raan: float   # right ascension of the ascending node
    argp: float   # argument of perigee
    nu: float     # true anomaly

    @property
    def period(self) -> float:
        """Orbital period in seconds."""
        return 2 * np.pi * np.sqrt(self.a**3 / MU)


def solve_kepler(M: float, e: float, tol: float = 1e-12, max_iter: int = 50) -> float:
    """Solve Kepler's equation M = E - e sin E for E (elliptical orbits) by Newton-Raphson."""
    if not 0 <= e < 1:
        raise ValueError(f"Elliptical orbits only (0 <= e < 1), got e={e}")
    M = np.mod(M, 2 * np.pi)
    E = M if e < 0.8 else np.pi  # standard starting guess
    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        dE = -f / (1 - e * np.cos(E))
        E += dE
        if abs(dE) < tol:
            return E
    raise RuntimeError(f"Kepler solver did not converge (M={M}, e={e})")


def mean_to_true(M: float, e: float) -> float:
    E = solve_kepler(M, e)
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))


def true_to_mean(nu: float, e: float) -> float:
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return np.mod(E - e * np.sin(E), 2 * np.pi)


def _rot(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == 1:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 3:
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError(axis)


def coe2rv(el: Elements, mu: float = MU) -> tuple[np.ndarray, np.ndarray]:
    """Elements -> position (km) and velocity (km/s) in the inertial frame."""
    p = el.a * (1 - el.e**2)
    r_pf = p / (1 + el.e * np.cos(el.nu)) * np.array([np.cos(el.nu), np.sin(el.nu), 0.0])
    v_pf = np.sqrt(mu / p) * np.array([-np.sin(el.nu), el.e + np.cos(el.nu), 0.0])
    Q = _rot(3, el.raan) @ _rot(1, el.i) @ _rot(3, el.argp)  # perifocal -> inertial
    return Q @ r_pf, Q @ v_pf


def rv2coe(r: np.ndarray, v: np.ndarray, mu: float = MU) -> Elements:
    """Position/velocity -> classical elements (non-circular, non-equatorial orbits)."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    n = np.cross([0.0, 0.0, 1.0], h)
    e_vec = ((vn**2 - mu / rn) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(e_vec)
    energy = vn**2 / 2 - mu / rn
    a = -mu / (2 * energy)
    i = np.arccos(h[2] / np.linalg.norm(h))

    nn = np.linalg.norm(n)
    raan = np.arccos(np.clip(n[0] / nn, -1, 1))
    if n[1] < 0:
        raan = 2 * np.pi - raan
    argp = np.arccos(np.clip(np.dot(n, e_vec) / (nn * e), -1, 1))
    if e_vec[2] < 0:
        argp = 2 * np.pi - argp
    nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * rn), -1, 1))
    if np.dot(r, v) < 0:
        nu = 2 * np.pi - nu
    return Elements(a, e, i, raan, argp, nu)
