"""Optional verification of the 2024 two-station test against original sources.

Run after grasse_source.py. Only these two source checks need SpiceyPy.
See docs/planets.md for the model, sources and the distinction between
auxiliary geometry, starting states and the held-out comparisons.
"""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

import grasse_source as archive
import laser_check as laser

DATA = laser.ROOT / "examples" / "lunar-states.json"
FRENCH = {
    "https://ftp.imcce.fr/pub/ephem/planets/inpop21a/inpop21a_TDB_m100_p100_spice.tar.gz":
    "63502ef870a173e6573ad41a85d946d2d9e23a73fb66ca51bab1410aac9e7673",
}
SPK = "inpop21a_TDB_m100_p100_spice.bsp"
SPK_HASH = "b78006be15427f667e30031e142ba7ec22945e38334c96f0d6d7a30478f975a9"
APACHE = (-1463999.073, -5166632.621, 3435012.802)  # APOL 7045, Earth fixed, m
BODIES = ("Earth", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")
IDS = (399, 301, 10, 1, 2, 4, 5, 6, 7, 8)


def monthly(sp):
    def states(epoch):
        t = sp.str2et(epoch + "-01 00:00:00 TDB")
        return [sp.spkezr(str(body), t, "J2000", "NONE", "0")[0].tolist() for body in IDS]

    return {f"2024-{i:02}": states(f"2024-{i:02}") for i in range(1, 13)}


def extract(sp, cache):
    polac, *kernels = archive.fetch(cache)
    (pack,) = archive.fetch(cache, FRENCH)
    with polac.open(encoding="latin-1") as src:
        other = list(archive.records(src, 70610))
    observed, _ = laser.read_results()
    for kernel in kernels:
        sp.furnsh(str(kernel))
    _, geometry = archive.build(sp, other, APACHE)
    initial = monthly(sp)
    t = sp.str2et("2025-01-01 00:00:00 TDB")
    extra = [sp.spkezr(str(i), t, "J2000", "NONE", "0")[0].tolist() for i in IDS[3:]]
    # Never let a SPICE lookup fall back to the other orbital solution.
    sp.kclear()
    sp.furnsh(str(kernels[0]))  # leap seconds
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        kernel = Path(temp) / SPK
        with tarfile.open(pack, mode="r:gz") as tar:
            member = tar.getmember(SPK)
            if not member.isfile() or member.size != 22318080:
                raise ValueError("unexpected INPOP21a file")
            with tar.extractfile(member) as stream, kernel.open("wb") as output:
                shutil.copyfileobj(stream, output)
        archive.check_hash(kernel, SPK_HASH)
        sp.furnsh(str(kernel))
        french = monthly(sp)
        comparison = {}
        for obs in sorted(observed + other):
            state = sp.spkezr("301", sp.str2et(obs.utc), "J2000", "NONE", "399")[0]
            # Match the resolution of the saved JPL states. Kilometres, km/s.
            comparison[obs.utc] = [round(float(x), 6 if i < 3 else 9) for i, x in enumerate(state)]
        sp.kclear()
    if len(comparison) != len(other) + len(observed):
        raise ValueError("time stamps must be unique across stations")
    return dict(
        bodies=list(BODIES), de440=initial, inpop21a=french, january_planets=extra,
        apache=[dict(observation=list(o), geometry=list(g)) for o, g in zip(other, geometry, strict=True)],
        inpop_moon=comparison,
    )


def compare(a, b, path=""):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("different keys at " + path)
        for key in a:
            compare(a[key], b[key], path + "/" + key)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, path + f"/{i}")
    elif isinstance(a, float):
        if not abs(a - b) <= 2e-6:
            raise ValueError("different coordinates at " + path)
    elif a != b:
        raise ValueError("different data at " + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=laser.ROOT / "results" / "ranging")
    parser.add_argument("--write", action="store_true", help="replace the archived inputs")
    args = parser.parse_args()
    try:
        import spiceypy as sp
    except ImportError:
        parser.error("this optional source check needs SpiceyPy 8.5.0")
    try:
        raw = extract(sp, args.cache)
    finally:
        sp.kclear()
    if args.write:
        def dump(value):
            return json.dumps(value, allow_nan=False, separators=(",", ":"))
        parts = []
        for name, value in raw.items():
            if isinstance(value, dict):
                text = "{\n" + ",\n".join(dump(k)+":"+dump(v) for k, v in value.items()) + "\n}"
            else:
                text = "[\n" + ",\n".join(map(dump, value)) + "\n]"
            parts.append(dump(name)+":"+text)
        DATA.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")
    compare(raw, json.loads(DATA.read_text(encoding="utf-8")))
    print(f"Verified {len(raw['apache'])} Apache Point records and {len(raw['inpop_moon'])} "
          "INPOP21a states, both sets of 2024 starts and seven January 2025 planets.")


if __name__ == "__main__":
    main()
