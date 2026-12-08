"""Two-line element sets: fetch from CelesTrak, cache, and evaluate with SGP4."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday

CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php?CATNR={norad}&FORMAT=TLE"


@dataclass
class TLE:
    name: str
    line1: str
    line2: str

    @property
    def satrec(self) -> Satrec:
        return Satrec.twoline2rv(self.line1, self.line2)

    @property
    def epoch(self) -> datetime:
        s = self.satrec
        year = 2000 + s.epochyr if s.epochyr < 57 else 1900 + s.epochyr
        return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=s.epochdays - 1)


def parse(text: str) -> TLE:
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) == 2:
        return TLE("UNKNOWN", *lines)
    if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
        return TLE(lines[0].strip(), lines[1], lines[2])
    raise ValueError("Expected a 2- or 3-line TLE")


def fetch(norad_id: int, cache_dir: Path = Path("data"), max_age_h: float = 12.0) -> TLE:
    """Fetch the latest TLE from CelesTrak, reusing a cached copy younger than max_age_h."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{norad_id}.tle"
    if path.exists():
        age_h = (datetime.now().timestamp() - path.stat().st_mtime) / 3600
        if age_h < max_age_h:
            return parse(path.read_text())
    req = urllib.request.Request(CELESTRAK.format(norad=norad_id),
                                 headers={"User-Agent": "orbit-propagator/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode()
    tle = parse(text)  # raises on "No GP data found" etc.
    path.write_text(text)
    return tle


def sgp4_state(tle: TLE, t: datetime) -> tuple[np.ndarray, np.ndarray]:
    """Position (km) and velocity (km/s) in the TEME frame at time t, from SGP4."""
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    err, r, v = tle.satrec.sgp4(jd, fr)
    if err:
        raise RuntimeError(f"SGP4 error code {err} at {t.isoformat()}")
    return np.array(r), np.array(v)
