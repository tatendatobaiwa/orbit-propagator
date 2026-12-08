"""Command-line demo.

    python -m orbitprop --norad 40697 --lat -24.6282 --lon 25.9231 --site Gaborone

Fetches the latest TLE, predicts passes over the site, plots the ground track,
and compares the J2 numerical propagator against SGP4.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import frames, passes, propagate, tle


def ground_track(tle_: tle.TLE, start, hours, step_s=30):
    lats, lons = [], []
    for k in range(int(hours * 3600 / step_s)):
        t = start + timedelta(seconds=k * step_s)
        r, _ = tle.sgp4_state(tle_, t)
        la, lo, _ = frames.ecef_to_geodetic(frames.teme_to_ecef(r, frames.julian_date(t)))
        lats.append(np.rad2deg(la))
        lons.append(np.rad2deg(lo))
    return np.array(lats), np.array(lons)


def plot_ground_track(tle_, start, hours, site, out: Path):
    lats, lons = ground_track(tle_, start, hours)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    breaks = np.where(np.abs(np.diff(lons)) > 180)[0] + 1  # split at the date line
    for seg_la, seg_lo in zip(np.split(lats, breaks), np.split(lons, breaks)):
        ax.plot(seg_lo, seg_la, lw=1, color="#1f6fa8")
    ax.plot(site[1], site[0], marker="*", ms=14, color="#d9822b", label=site[2])
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (deg)", ylabel="Latitude (deg)",
           title=f"{tle_.name} ground track, {hours:.0f} h from {start:%Y-%m-%d %H:%M} UTC (SGP4)")
    ax.set_xticks(range(-180, 181, 30))
    ax.set_yticks(range(-90, 91, 30))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_j2_vs_sgp4(tle_, hours, out: Path) -> float:
    r0, v0 = tle.sgp4_state(tle_, tle_.epoch)
    ts, s = propagate.propagate(r0, v0, hours * 3600, step_s=10.0)
    ts_k, err = ts[::30], []
    for k, tk in enumerate(ts_k):
        r_ref, _ = tle.sgp4_state(tle_, tle_.epoch + timedelta(seconds=float(tk)))
        err.append(np.linalg.norm(s[k * 30, :3] - r_ref))
    _, s2 = propagate.propagate(r0, v0, hours * 3600, step_s=10.0, include_j2=False)
    err2b = [np.linalg.norm(s2[k * 30, :3] - tle.sgp4_state(tle_, tle_.epoch + timedelta(seconds=float(tk)))[0])
             for k, tk in enumerate(ts_k)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(ts_k / 3600, err2b, color="#9aa7b1", lw=1.2, label="Two-body only")
    ax.plot(ts_k / 3600, err, color="#1f6fa8", lw=1.6, label="Two-body + J2 (this project)")
    ax.set(yscale="log", xlabel="Hours since TLE epoch", ylabel="Position difference vs SGP4 (km)",
           title=f"{tle_.name}: numerical propagator vs SGP4")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return float(err[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norad", type=int, default=40697, help="NORAD catalogue id (default: Sentinel-2A)")
    ap.add_argument("--tle-file", type=Path, help="use a local TLE file instead of fetching")
    ap.add_argument("--lat", type=float, default=-24.6282)
    ap.add_argument("--lon", type=float, default=25.9231)
    ap.add_argument("--alt-km", type=float, default=1.0)
    ap.add_argument("--site", default="Gaborone")
    ap.add_argument("--hours", type=float, default=72)
    ap.add_argument("--min-el", type=float, default=10)
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args(argv)

    t = tle.parse(a.tle_file.read_text()) if a.tle_file else tle.fetch(a.norad)
    a.out.mkdir(exist_ok=True)
    start = t.epoch
    print(f"{t.name}  epoch {t.epoch:%Y-%m-%d %H:%M:%S} UTC\n")

    ps = passes.find_passes(lambda dt: tle.sgp4_state(t, dt)[0], start, a.hours,
                            a.lat, a.lon, a.alt_km, a.min_el)
    print(f"Passes over {a.site} ({a.lat:.4f}, {a.lon:.4f}) above {a.min_el:.0f} deg, next {a.hours:.0f} h:")
    print(f"{'Rise (UTC)':<20}{'Max el deg':>8}{'Dur':>8}  {'Az deg rise -> set':>16}")
    for p in ps:
        print(f"{p.rise:%Y-%m-%d %H:%M:%S}{p.max_elevation_deg:7.1f} {str(p.duration).split('.')[0][2:]:>8}"
              f"  {p.rise_azimuth_deg:6.0f} -> {p.set_azimuth_deg:4.0f}")

    plot_ground_track(t, start, 6, (a.lat, a.lon, a.site), a.out / "ground_track.png")
    final = plot_j2_vs_sgp4(t, 24, a.out / "j2_vs_sgp4.png")
    print(f"\nJ2 propagator vs SGP4 after 24 h: {final:.1f} km")
    print(f"Plots written to {a.out.resolve()}")


if __name__ == "__main__":
    main()
