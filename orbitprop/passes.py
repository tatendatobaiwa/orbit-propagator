"""Satellite pass prediction over a ground site."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

import numpy as np

from .frames import julian_date, look_angles, teme_to_ecef

StateFn = Callable[[datetime], np.ndarray]  # time -> TEME position (km)


@dataclass
class Pass:
    rise: datetime
    culmination: datetime
    set: datetime
    max_elevation_deg: float
    rise_azimuth_deg: float
    set_azimuth_deg: float

    @property
    def duration(self) -> timedelta:
        return self.set - self.rise


def elevation(pos_fn: StateFn, t: datetime, lat: float, lon: float, h: float):
    r_ecef = teme_to_ecef(pos_fn(t), julian_date(t))
    return look_angles(r_ecef, lat, lon, h)


def _bisect(pos_fn, lat, lon, h, t0, t1, min_el, rising: bool, tol_s=0.5) -> datetime:
    """Find when elevation crosses min_el between t0 and t1."""
    while (t1 - t0).total_seconds() > tol_s:
        mid = t0 + (t1 - t0) / 2
        above = elevation(pos_fn, mid, lat, lon, h)[1] >= min_el
        if above == rising:
            t1 = mid
        else:
            t0 = mid
    return t0 + (t1 - t0) / 2


def find_passes(pos_fn: StateFn, start: datetime, hours: float, lat_deg: float, lon_deg: float,
                h_km: float = 0.0, min_elevation_deg: float = 10.0, step_s: float = 30.0) -> list[Pass]:
    """Scan for passes above min_elevation_deg, refining rise/set times by bisection."""
    lat, lon, min_el = np.deg2rad(lat_deg), np.deg2rad(lon_deg), np.deg2rad(min_elevation_deg)
    times = [start + timedelta(seconds=k * step_s) for k in range(int(hours * 3600 / step_s) + 1)]
    els = np.array([elevation(pos_fn, t, lat, lon, h_km)[1] for t in times])
    above = els >= min_el

    passes: list[Pass] = []
    k = 1 if above[0] else 0  # skip a pass already in progress at the start
    while k < len(times):
        if above[k] and not above[k - 1]:
            rise = _bisect(pos_fn, lat, lon, h_km, times[k - 1], times[k], min_el, rising=True)
            j = k
            while j < len(times) and above[j]:
                j += 1
            if j == len(times):
                break  # pass runs past the end of the window
            set_ = _bisect(pos_fn, lat, lon, h_km, times[j - 1], times[j], min_el, rising=False)
            # culmination: fine scan around the coarse maximum
            kmax = k + int(np.argmax(els[k:j]))
            fine = [times[kmax] + timedelta(seconds=s) for s in range(-int(step_s), int(step_s) + 1)]
            fine_el = [elevation(pos_fn, t, lat, lon, h_km)[1] for t in fine]
            m = int(np.argmax(fine_el))
            passes.append(Pass(
                rise=rise, culmination=fine[m], set=set_,
                max_elevation_deg=float(np.rad2deg(fine_el[m])),
                rise_azimuth_deg=float(np.rad2deg(elevation(pos_fn, rise, lat, lon, h_km)[0])),
                set_azimuth_deg=float(np.rad2deg(elevation(pos_fn, set_, lat, lon, h_km)[0])),
            ))
            k = j
        k += 1
    return passes
