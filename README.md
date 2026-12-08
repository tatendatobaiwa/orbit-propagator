# orbit-propagator

A small, tested orbital mechanics toolkit in Python. It predicts when Earth observation satellites pass over a site and compares a hand-written numerical propagator against the industry-standard SGP4 model.

Built as the first step of an Earth observation pipeline: knowing exactly when Sentinel-2 flies over Botswana is where an imagery workflow starts.

![Sentinel-2A ground track](docs/ground_track.png)

## What it does
- **Orbital elements ↔ state vectors:** Kepler's equation (Newton-Raphson), `coe2rv` / `rv2coe`.
- **Numerical propagator:** two-body gravity plus the **J2** oblateness perturbation, integrated with fixed-step RK4.
- **Reference frames:** Julian date, GMST (IAU-82), TEME → ECEF, WGS-84 geodetic coordinates, and topocentric azimuth/elevation/range.
- **TLE handling:** fetches current elements from CelesTrak (cached), evaluated with SGP4.
- **Pass prediction:** rise, culmination and set over any ground site, with rise/set refined to ±0.5 s by bisection.

## Results

**J2 propagator vs SGP4 (Sentinel-2A, 24 h).** Two-body motion alone drifts by about 450 km in a day. Adding J2 brings that down to about **2 km**. The remaining gap is the atmospheric drag and higher-order terms that SGP4 models and this propagator deliberately leaves out.

![J2 vs SGP4](docs/j2_vs_sgp4.png)

**Sentinel-2A passes over Gaborone** (above 10° elevation, from the TLE epoch):
```
Rise (UTC)          Max el deg     Dur  Az deg rise -> set
2026-12-01 07:33:39   23.8    08:11      57 ->  161
2026-12-01 09:12:35   27.5    08:48     336 ->  220
2026-12-01 19:55:26   17.9    06:56     126 ->   41
2026-12-01 21:33:35   35.8    09:27     188 ->  318
2026-12-02 07:06:46   11.1    02:53      96 ->  129
2026-12-02 08:41:57   59.5    10:17       1 ->  201
2026-12-02 21:03:23   77.2    10:25     171 ->  342
```
As a sanity check: Sentinel-2 is sun-synchronous with a 10:30 descending node. The daytime passes come from the north (descending) at about 09:00–11:00 local solar time, and the night passes come from the south (ascending).

## Validation (17 tests, `pytest`)
- Kepler's equation solved to 1e-11 for e from 0 to 0.99. Round trips for elements ↔ state and mean ↔ true anomaly.
- `rv2coe` reproduces **Vallado Example 2-5**. GMST reproduces **Vallado Example 3-5** (152.578788°).
- Two-body propagation conserves energy to 1e-9 and closes the orbit to within 50 m after one period.
- J2 nodal precession for a Sentinel-2-like orbit matches the analytic sun-synchronous rate (~0.986°/day) to within 3%.
- Julian date matches the `sgp4` library. Geodetic conversion round-trips. Elevation is exactly 90° for a satellite directly overhead.
- The J2 propagator stays within 50 km of SGP4 over a day (observed: about 2 km). Passes are well-formed.

## Usage
```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (use bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m pytest -q
python -m orbitprop --norad 40697 --lat -24.6282 --lon 25.9231 --site Gaborone --hours 72
```
`--norad` takes any catalogue number (e.g. 42063 Sentinel-2B, 25544 ISS). Plots go to `output/`.

## Known limitations
- TEME → ECEF uses GMST only (no equation of equinoxes or polar motion). Ground error is well under 1 km, which is fine for pass prediction but not for precise orbit determination.
- The numerical propagator models J2 only: no drag, third-body or solar radiation pressure. Use SGP4 with TLEs for operational predictions.
- Fixed-step RK4. An adaptive integrator (e.g. RKF45 / DOP853) is a natural next step.

## Next
Use these pass predictions to pick cloud-free Sentinel-2 acquisitions over Botswana for an NDVI change-detection analysis.
