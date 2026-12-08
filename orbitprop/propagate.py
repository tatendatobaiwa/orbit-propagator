"""Numerical orbit propagation: two-body gravity plus the J2 oblateness perturbation, RK4."""
from __future__ import annotations

import numpy as np

from .constants import J2, MU, R_EARTH


def accel(r: np.ndarray, include_j2: bool = True) -> np.ndarray:
    """Gravitational acceleration (km/s^2) at inertial position r (km)."""
    x, y, z = r
    rn2 = x * x + y * y + z * z
    rn = np.sqrt(rn2)
    a = -MU * r / (rn2 * rn)
    if include_j2:
        k = 1.5 * J2 * MU * R_EARTH**2 / rn**5
        zz = 5 * z * z / rn2
        a = a + k * np.array([x * (zz - 1), y * (zz - 1), z * (zz - 3)])
    return a


def _deriv(state: np.ndarray, include_j2: bool) -> np.ndarray:
    return np.concatenate([state[3:], accel(state[:3], include_j2)])


def propagate(r0, v0, duration_s: float, step_s: float = 10.0, include_j2: bool = True):
    """Integrate from (r0, v0) for duration_s seconds with fixed-step RK4.

    Returns (t, states) where t has shape (N,) in seconds since start and
    states has shape (N, 6) = [x, y, z, vx, vy, vz] in km and km/s.
    """
    n_steps = int(np.ceil(duration_s / step_s))
    t = np.linspace(0.0, n_steps * step_s, n_steps + 1)
    states = np.empty((n_steps + 1, 6))
    s = np.concatenate([np.asarray(r0, float), np.asarray(v0, float)])
    states[0] = s
    h = step_s
    for k in range(n_steps):
        k1 = _deriv(s, include_j2)
        k2 = _deriv(s + 0.5 * h * k1, include_j2)
        k3 = _deriv(s + 0.5 * h * k2, include_j2)
        k4 = _deriv(s + h * k3, include_j2)
        s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        states[k + 1] = s
    return t, states


def specific_energy(state: np.ndarray) -> float:
    """Two-body specific orbital energy (km^2/s^2); conserved when J2 is off."""
    r, v = state[:3], state[3:]
    return 0.5 * np.dot(v, v) - MU / np.linalg.norm(r)


def j2_raan_rate(a: float, e: float, i: float) -> float:
    """Analytic secular RAAN drift due to J2 (rad/s)."""
    n = np.sqrt(MU / a**3)
    p = a * (1 - e**2)
    return -1.5 * n * J2 * (R_EARTH / p) ** 2 * np.cos(i)
