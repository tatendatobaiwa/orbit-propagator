from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from sgp4.api import jday

from orbitprop import frames, kepler, passes, propagate, tle
from orbitprop.constants import R_EARTH

DEG = np.pi / 180
FIXTURE = Path(__file__).parent / "fixtures" / "sentinel2.tle"


def s2a() -> tle.TLE:
    return tle.parse("\n".join(FIXTURE.read_text().splitlines()[:3]))


# ---------- Kepler ----------
@pytest.mark.parametrize("e", [0.0, 0.1, 0.5, 0.9, 0.99])
def test_kepler_equation_solved(e):
    for M in np.linspace(0, 2 * np.pi, 37):
        E = kepler.solve_kepler(M, e)
        assert abs(E - e * np.sin(E) - np.mod(M, 2 * np.pi)) < 1e-11


def test_mean_true_roundtrip():
    for e in [0.001, 0.3, 0.8]:
        for M in np.linspace(0.1, 6.2, 20):
            assert kepler.true_to_mean(kepler.mean_to_true(M, e), e) == pytest.approx(M, abs=1e-10)


def test_coe_rv_roundtrip():
    el = kepler.Elements(a=7167.0, e=0.0012, i=98.57 * DEG, raan=47.7 * DEG, argp=93.3 * DEG, nu=200 * DEG)
    back = kepler.rv2coe(*kepler.coe2rv(el))
    for name in ["a", "e", "i", "raan", "argp", "nu"]:
        assert getattr(back, name) == pytest.approx(getattr(el, name), rel=1e-9, abs=1e-9), name


def test_rv2coe_vallado_example_2_5():
    """Vallado, Fundamentals of Astrodynamics, Example 2-5."""
    r = [6524.834, 6862.875, 6448.296]
    v = [4.901327, 5.533756, -1.976341]
    el = kepler.rv2coe(r, v)
    assert el.a == pytest.approx(36127.343, abs=1.0)
    assert el.e == pytest.approx(0.832853, abs=1e-5)
    assert el.i / DEG == pytest.approx(87.870, abs=0.01)
    assert el.raan / DEG == pytest.approx(227.89, abs=0.01)
    assert el.argp / DEG == pytest.approx(53.38, abs=0.01)
    assert el.nu / DEG == pytest.approx(92.335, abs=0.01)


# ---------- Propagator ----------
LEO = kepler.Elements(a=R_EARTH + 786, e=0.001, i=98.57 * DEG, raan=0.5, argp=1.0, nu=0.3)


def test_two_body_conserves_energy_and_closes_orbit():
    r0, v0 = kepler.coe2rv(LEO)
    t, s = propagate.propagate(r0, v0, LEO.period, step_s=5.0, include_j2=False)
    e0 = propagate.specific_energy(s[0])
    drift = max(abs(propagate.specific_energy(x) - e0) / abs(e0) for x in s)
    assert drift < 1e-9
    # after exactly one period (last step may overshoot slightly) the orbit closes
    r_end, v_end = s[-1, :3], s[-1, 3:]
    overshoot = t[-1] - LEO.period
    assert np.linalg.norm(r_end - v_end * overshoot - r0) < 0.05  # km


def test_j2_raan_drift_matches_theory_sun_synchronous():
    """A Sentinel-2-like orbit should precess ~+0.986 deg/day (sun-synchronous)."""
    r0, v0 = kepler.coe2rv(LEO)
    n_orbits = 72  # ~5 days
    t, s = propagate.propagate(r0, v0, n_orbits * LEO.period, step_s=20.0)
    raan0 = kepler.rv2coe(s[0, :3], s[0, 3:]).raan
    raan1 = kepler.rv2coe(s[-1, :3], s[-1, 3:]).raan
    measured = np.rad2deg(np.mod(raan1 - raan0 + np.pi, 2 * np.pi) - np.pi) / (t[-1] / 86400)
    theory = np.rad2deg(propagate.j2_raan_rate(LEO.a, LEO.e, LEO.i)) * 86400
    assert theory == pytest.approx(0.986, abs=0.02)
    assert measured == pytest.approx(theory, rel=0.03)


# ---------- Time & frames ----------
def test_julian_date_matches_sgp4():
    t = datetime(2026, 12, 1, 6, 30, 15, tzinfo=timezone.utc)
    jd, fr = jday(2026, 12, 1, 6, 30, 15)
    assert frames.julian_date(t) == pytest.approx(jd + fr, abs=1e-9)


def test_gmst_vallado_example_3_5():
    """Vallado Example 3-5: 1992-08-20 12:14 UT1 -> GMST 152.578787886 deg."""
    jd = frames.julian_date(datetime(1992, 8, 20, 12, 14))
    assert np.rad2deg(frames.gmst(jd)) == pytest.approx(152.578787886, abs=1e-4)


def test_geodetic_roundtrip():
    for lat, lon, h in [(-24.65, 25.91, 1.0), (60.0, -120.0, 0.0), (0.0, 180.0, 786.0)]:
        r = frames.geodetic_to_ecef(lat * DEG, lon * DEG, h)
        la, lo, hh = frames.ecef_to_geodetic(r)
        assert la / DEG == pytest.approx(lat, abs=1e-9)
        assert np.mod(lo / DEG, 360) == pytest.approx(np.mod(lon, 360), abs=1e-9)
        assert hh == pytest.approx(h, abs=1e-6)


def test_satellite_directly_overhead_has_90_deg_elevation():
    lat, lon = -24.65 * DEG, 25.91 * DEG
    sat = frames.geodetic_to_ecef(lat, lon, 786.0)
    _, el, rng = frames.look_angles(sat, lat, lon, 0.0)
    assert el / DEG == pytest.approx(90.0, abs=1e-6)
    assert rng == pytest.approx(786.0, abs=1e-6)


# ---------- TLE / SGP4 / passes ----------
def test_tle_fixture_parses_as_sentinel_2a():
    t = s2a()
    assert t.name == "SENTINEL-2A"
    assert t.satrec.satnum == 40697
    r, _ = tle.sgp4_state(t, t.epoch)
    assert 7100 < np.linalg.norm(r) < 7200  # ~786 km altitude


def test_j2_propagator_tracks_sgp4_within_tens_of_km_over_a_day():
    t = s2a()
    r0, v0 = tle.sgp4_state(t, t.epoch)
    ts, s = propagate.propagate(r0, v0, 86400, step_s=10.0)
    errs = [np.linalg.norm(s[k, :3] - tle.sgp4_state(t, t.epoch + timedelta(seconds=float(ts[k])))[0])
            for k in range(0, len(ts), 360)]
    assert max(errs) < 50.0  # J2-only vs SGP4: drag and higher harmonics cause km-level drift


def test_passes_over_gaborone_are_well_formed():
    t = s2a()
    ps = passes.find_passes(lambda dt: tle.sgp4_state(t, dt)[0], t.epoch, 48, -24.6282, 25.9231,
                            h_km=1.0, min_elevation_deg=10)
    assert len(ps) >= 2  # a polar LEO passes any mid-latitude site several times in 2 days
    for p in ps:
        assert p.rise < p.culmination < p.set
        assert 10 <= p.max_elevation_deg <= 90
        assert timedelta(minutes=1) < p.duration < timedelta(minutes=16)
