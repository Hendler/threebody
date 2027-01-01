"""Rebuild the laser experiment from the original POLAC file and NASA kernels.

Only this source verification step needs SpiceyPy. The working data and
the one-thread, standard-library comparison are in examples/ and laser_check.py.
"""

import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

import laser_check as laser

NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/"
SOURCES = {
    "https://polac.obspm.fr/observations/TOTALOBS6924.DAT": "1b1efeaf7209d9d04fbbfed6e81c4d2a5f6013deef981c1ae83c9a7e6d488e0e",
    NAIF + "lsk/naif0012.tls": "678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b",
    NAIF
    + "fk/satellites/moon_de440_250416.tf": "a47c71e9c9f33796bdafb2c9d69a7ee447b6016ecad80f71cd6f3e479f9cf768",
    NAIF
    + "pck/moon_pa_de440_200625.bpc": "60cd55aa401ea2ea97360636f567554bfe4e37bb829f901b4460a455dfaf783f",
    NAIF
    + "pck/earth_620120_260806.bpc": "652b02c0b3a5a283d393497f7f96e1fe4aa47ee6dcc035a089eb9e6b5df86643",
    NAIF
    + "spk/planets/de440s.bsp": "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2",
}

# GRSM 7845 Earth-fixed coordinates, metres. See docs/laser.md.
GRASSE = (4581691.939, 556196.368, 4389355.287)
# Park et al. (2021), Table 1, DE440 principal axes in metres, POLAC index order.
MIRRORS = (
    (1591967.049, 690698.573, 21004.461),
    (1114291.452, -781299.273, 1076059.049),
    (1652689.369, -520998.431, -109729.869),
    (1554678.104, 98094.498, 765005.863),
    (1339363.598, 801870.995, 756359.260),
)


def fetch(directory, sources=SOURCES):
    directory.mkdir(exist_ok=True, parents=True)
    paths = []
    for url, digest in sources.items():
        path = directory / url.rsplit("/", 1)[-1]
        if not path.exists():
            print("Fetching", path.name, flush=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                source = Path(tmp) / path.name
                with (
                    urllib.request.urlopen(url, timeout=120) as response,
                    source.open("wb") as stream,
                ):
                    while chunk := response.read(262144):
                        if stream.tell() + len(chunk) > 34_000_000:
                            raise ValueError("source exceeds expected size")
                        stream.write(chunk)
                check_hash(source, digest)
                source.replace(path)
        else:
            check_hash(path, digest)
        paths.append(path)
    return paths


def check_hash(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected source contents in {path.name}")


def records(lines, station=1910):
    """Select every 2024 normal point at one station before computing any residual."""
    for s in lines:
        if s[2:6] != "2024" or int(s[38:43]) != station:
            continue
        if s[0] != "5":
            raise ValueError("expected POLAC MINI format")
        utc = f"{s[2:6]}-{s[6:8]}-{s[8:10]}T{s[10:12]}:{s[12:14]}:{s[14:16]}.{s[16:23]}"
        yield laser.Observation(
            utc, int(s[37]), int(s[23:37]), int(s[56:62]) / 100, int(s[68:73]) / 10
        )


def build(spice, measurements, site=GRASSE):
    def state(body, t, origin="0"):
        # Geometric vectors. Light travel is modeled in laser_check, exactly once.
        return spice.spkezr(str(body), t, "J2000", "NONE", origin)[0].tolist()

    def fixed(frame, point, t):
        body = [v / 1000 for v in point] + [0] * 3
        return (spice.sxform(frame, "J2000", t) @ body).tolist()

    def rounded(xs, places):
        return [round(x, n) for x, n in zip(xs, places, strict=True)]

    starts = {}
    samples = []
    for measurement in measurements:
        month = measurement.utc[:7]
        if month not in starts:
            start = spice.str2et(month + "-01 00:00:00 TDB")
            starts[month] = [state(body, start) for body in (10, 399, 301)]
        t = spice.str2et(measurement.utc)
        ground = fixed("ITRF93", site, t)
        reflector = fixed("MOON_PA_DE440", MIRRORS[measurement.target], t)
        # Millimetres for positions. The velocity is used for a few seconds.
        digits = [6] * 3 + [9] * 3
        samples.append(
            laser.Geometry(
                measurement.utc,
                round(t - start, 7),
                rounded(state(10, t, "399")[:3], [1] * 3),
                rounded(state(399, t)[3:], [9] * 3),
                rounded(ground, digits),
                rounded(reflector, digits),
                rounded(state(301, t, "399"), digits),
            )
        )
    return starts, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=laser.ROOT / "results" / "ranging")
    parser.add_argument("--write", action="store_true", help="regenerate the two checked-in files")
    args = parser.parse_args()
    try:
        import spiceypy as sp
    except ImportError:
        parser.error("this optional download step needs SpiceyPy. See docs/laser.md")
    source, *kernels = fetch(args.cache)
    with source.open(encoding="latin-1") as f:
        measurements = list(records(f))
    try:
        for path in kernels:
            sp.furnsh(str(path))
        starts, samples = build(sp, measurements)
    finally:
        sp.kclear()
    if args.write:
        laser.write(measurements, starts, samples)
    observed, _ = laser.read_results()
    saved, geometry = laser.read_geometry()
    if measurements != observed or saved.keys() != starts.keys() or len(samples) != len(geometry):
        parser.error("measurement selection or dates differ")
    for month in starts:
        for a, b in zip(saved[month], starts[month], strict=True):
            if max(abs(x - y) for x, y in zip(a, b, strict=True)) > 1e-7:
                parser.error(f"initial state differs for {month}")
    for row, cached in zip(samples, geometry, strict=True):
        if row.utc != cached.utc or abs(row.elapsed - cached.elapsed) > 1e-6:
            parser.error("time stamps differ")
        for x, y in zip(row[2:], cached[2:], strict=True):
            if max(abs(p - q) for p, q in zip(x, y, strict=True)) > 2e-6:
                parser.error(f"geometry differs at {row.utc}")
    print(
        f"Verified {len(observed)} Grasse observations, {len(starts)} starting states and all geometry."
    )


if __name__ == "__main__":
    main()
