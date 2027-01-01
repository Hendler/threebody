"""Optional extraction of PHEMU15 Io–Europa astrometry and forecast inputs.

Requires SpiceyPy and the public archives cited in docs/jupiter.md. The
forecast and tests read the small archived data set without these downloads.
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request

import grasse_source as archive

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "jupiter.json"
NSDB = "https://nsdb.imcce.fr/obsphe/obsphe-en/Jmu/"
SOURCES = {
    NSDB+"phemu15-astrom.html": "7f7fd55c1b80562c178fc3895f653a3d9d06e85d390176e7606b4393c2598218",
    NSDB+"phemu15-explan2_e.htm": "ab55ce8642ecc9a4f594ecf6e4a4b3a2f448386f09f1352bcb411f81e8a4694a",
    **{url: hash_ for url, hash_ in archive.SOURCES.items()
       if url.endswith(("naif0012.tls", "earth_620120_260806.bpc", "de440s.bsp"))},
}
C = 299792.458
DAY = 86400
SPAN = 120
J2000 = 2451545


@dataclass(frozen=True, order=True)
class Observation:
    utc: str
    station: str
    pair: str
    xy: list[float]
    residual: list[float]


def select(lines):
    """First type (both coordinates), normal quality, occultations only."""
    for line in lines:
        fields = line.partition("<")[0].split()
        if len(fields) != 18 or fields[1] not in ("1o2", "2o1") or fields[16] != "0":
            continue
        date = datetime.strptime(" ".join(fields[2:8]), "%Y %m %d %H %M %S.%f")
        yield Observation(date.isoformat(timespec="milliseconds"), fields[0], fields[1],
                          list(map(float, fields[8:10])), list(map(float, fields[12:14])))


def query(cache, target, epochs):
    """ICRF geometric vectors. All queries are small and run sequentially."""
    # Short URLs are portable across proxies.
    if len(epochs) > 55:
        return {**query(cache, target, epochs[:55]), **query(cache, target, epochs[55:])}
    times = ",".join(f"'{J2000+et/DAY:.10f}'" for et in epochs)
    params = dict(format="json", COMMAND=str(target), CENTER="500@5" if target == 599 else "500@599",
                  OBJ_DATA="NO", EPHEM_TYPE="VECTORS", TLIST=times, TIME_TYPE="TDB",
                  REF_PLANE="FRAME", REF_SYSTEM="ICRF", VEC_TABLE="2", VEC_CORR="NONE",
                  OUT_UNITS="KM-S", CSV_FORMAT="YES")
    url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(
        {k: v if k in {"format", "TLIST"} else f"'{v}'" for k, v in params.items()},
        quote_via=urllib.parse.quote)
    path = cache / f"{target}-{hashlib.sha256(url.encode()).hexdigest()[:16]}.json"
    if path.exists():
        raw = path.read_bytes()
    else:
        print(f"Fetching JPL Horizons {target} at {len(epochs)} epochs", flush=True)
        with urllib.request.urlopen(url, timeout=75) as response:
            raw = response.read(250_000)
    result = json.loads(raw)
    if "error" in result:
        raise ValueError(result["error"])
    head, _, rest = result["result"].partition("$$SOE")
    center = "Jupiter Barycenter (5)" if target == 599 else "Jupiter (599)"
    tags = ("jup365", f"({target})", "Center body name: "+center, "Reference frame : ICRF",
            "GEOMETRIC cartesian states", "Output units    : KM-S")
    if not rest or any(tag.lower() not in head.lower() for tag in tags):
        raise ValueError("Check the Horizons target and solution\n"+head[:800])
    rows = csv.reader(rest.partition("$$EOE")[0].strip().splitlines())
    output = {}
    for time, row in zip(epochs, rows, strict=True):
        if abs((float(row[0])-J2000)*DAY-time) > .0001:
            raise ValueError("Horizons epoch mismatch")
        output[time] = list(map(float, row[2:8]))
    if not path.exists():
        path.write_bytes(raw)
    return output


def sight(sp, obs, site, offset=0):
    """Observer at reception to Jupiter barycenter at approximate emission."""
    t = sp.str2et(obs.utc) + offset
    lon, lat, height = site
    fixed = sp.georec(math.radians(lon), math.radians(lat), height/1000,
                      6378.137, 1/298.257223563)
    earth = sp.spkezr("399", t, "J2000", "NONE", "0")[0][:3]
    observer = earth + sp.pxform("ITRF93", "J2000", t) @ fixed
    emitted = t
    for _ in range(5):
        state = sp.spkezr("5", emitted, "J2000", "NONE", "0")[0]
        state[:3] -= observer
        emitted = t - math.hypot(*state[:3])/C
    return emitted, state.tolist()


def extract(sp, cache):
    table, locations, *kernels = archive.fetch(cache, SOURCES)
    rows = sorted(select(table.read_text().splitlines()))
    stations = {o.station for o in rows}
    coords = {p[0]: list(map(float, p[1:4])) for line in locations.read_text().splitlines()
              if (p := line.split()) and p[0] in stations}
    if len(rows) != 100 or len(stations) != 49 or coords.keys() != stations:
        raise ValueError("Recheck the PHEMU15 observing sample")
    try:
        for path in kernels:
            sp.furnsh(str(path))
        months = sorted({o.utc[:7] for o in rows})
        starts = {month: sp.str2et(month+"-01 00:00:00 TDB") for month in months}
        rays = [sight(sp, o, coords[o.station]) for o in rows]
        edges = [[sight(sp, o, coords[o.station], dt) for dt in (-SPAN, SPAN)] for o in rows]
        sun = {t: sp.spkezr("10", t, "J2000", "NONE", "5")[0].tolist() for t in starts.values()}
    finally:
        sp.kclear()
    epochs = sorted(set(starts.values()).union(t for t, _ in rays))
    states = {i: query(cache, i, epochs if i in (501, 502, 599) else list(starts.values()))
              for i in (599, 501, 502, 503, 504)}
    initial = {}
    for month, t in starts.items():
        rel = [x-y for x,y in zip(sun[t], states[599][t], strict=True)]
        initial[month] = [states[i][t] for i in (501, 502, 503, 504)] + [rel]
    data = []
    for obs, (time, ray), ends in zip(rows, rays, edges, strict=True):
        sightline = [x+y for x,y in zip(ray, states[599][time], strict=True)]
        elapsed = time-starts[obs.utc[:7]]
        if not 0 < elapsed < 31*DAY:
            raise ValueError("Emission outside start month")
        # For the two playback endpoints only, extrapolate Jupiter's
        # small offset from the system barycenter for at most 121 s.
        frames = []
        for e, edge in ends:
            shift = states[599][time].copy()
            for k in range(3):
                shift[k] += shift[k+3]*(e-time)
            frames.append(dict(elapsed=elapsed+(e-time), light=math.hypot(*edge[:3])/C,
                               ray=[x+y for x,y in zip(edge, shift, strict=True)]))
        data.append(dict(**vars(obs), elapsed=elapsed, ray=sightline, frames=frames,
                         light=math.hypot(*ray[:3])/C, jpl=[states[501][time], states[502][time]]))
    return dict(starts=initial, observations=data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT/"results"/"ranging")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    import spiceypy as sp
    data = extract(sp, args.cache)
    if args.write:
        DATA.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
    from planet_source import compare
    compare(data, json.loads(DATA.read_text()))
    print("Verified 100 occultation measurements and seven monthly starts.")


if __name__ == "__main__":
    main()
