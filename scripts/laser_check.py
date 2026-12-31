"""Compare Moon forecasts to laser round trips at Grasse in 2024.

All lengths inside the observation model are in km, velocities in km/s and
elapsed times in seconds. The public report uses metres of equivalent one-way
range, c times the round-trip interval divided by two. See docs/laser.md.
"""

import argparse
import csv
from datetime import date
from itertools import groupby
import json
import math
from pathlib import Path
import statistics
from typing import NamedTuple

import lunar_check as lunar
from triangle import add, dot, norm, scale, sub

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "examples" / "grasse-geometry.json"
RESULTS = ROOT / "examples" / "grasse-2024.csv"
C = 299792.458
SUN, EARTH, _ = lunar.GM
LC = 1.48082686741e-8
SPIN = 7.292115e-5
TARGETS = ("Apollo 11", "Lunokhod 1", "Apollo 14", "Apollo 15", "Lunokhod 2")
MODELS = ("Earth + Moon", "Sun + Earth + Moon", "JPL DE440")


class Observation(NamedTuple):
    utc: str
    target: int
    ticks: int  # Round trip in 0.1 ps
    pressure: float
    wavelength: float

    @property
    def metres(self):
        return C * 500 * self.ticks * 1e-13


class Geometry(NamedTuple):
    utc: str
    elapsed: float
    sun: list
    earth_velocity: list
    ground: list
    reflector: list
    moon: list


class BelowHorizon(ValueError):
    """This predicted target has no visible return at the station."""


def shift(position, velocity, t):
    return add(position, scale(velocity, t))


def light_range(q, v, g, pressure, *, simple=False):
    """Predict range from a Moon-Earth state at launch. No measured time-of-flight input."""
    # Inertial components at launch. Station and mirror rotate with their bodies.
    station, station_speed = g.ground[:3], g.ground[3:]
    reflector, mirror_speed = g.reflector[:3], g.reflector[3:]
    if simple:
        # Cross-check. One simultaneous geometric distance near the bounce,
        # ignoring atmosphere, relativity and Earth's barycentric translation.
        delta = sub(add(q, reflector), station)
        speed = sub(add(v, mirror_speed), station_speed)
        return 1000 * norm(shift(delta, speed, norm(delta) / C))

    velocity = g.earth_velocity
    sun = g.sun
    potential = SUN / norm(sun)
    earth_acceleration = scale(sun, potential / dot(sun, sun))

    # Leading conversion of offsets and short clock intervals to TDB.
    def offset(r, u):
        return sub(scale(r, 1 - LC - potential / C**2), scale(u, 0.5 * dot(u, r) / C**2))

    rate = 1 + LC - (potential + dot(velocity, velocity) / 2 + dot(velocity, station_speed)) / C**2
    launch = offset(station, velocity)
    mirror = offset(reflector, add(velocity, v))
    spin = scale((station[0], station[1], 0), -(SPIN**2))

    def earth(dt):
        return shift(scale(velocity, dt), earth_acceleration, dt**2 / 2)

    def leg(telescope, site, bounce, lunar_point):
        # site and lunar_point are Earth-relative. The endpoints of the
        # light ray share barycentric axes and an origin at Earth at launch.
        ray = sub(bounce, telescope)
        d = norm(ray)
        elevation = dot(site, ray) / (norm(site) * d)
        if elevation <= 0:
            raise BelowHorizon("target below the observing horizon")
        # Approximate pressure-only optical delay with a flat atmosphere.
        air = 0.002416579 * pressure / (1000 * elevation)
        delay = 0
        for gm, radii in (
            (SUN, norm(sub(telescope, sun)) + norm(sub(bounce, sun))),
            (EARTH, norm(site) + norm(lunar_point)),
        ):
            delay += 2 * gm / C**2 * math.log1p(2 * d / (radii - d))
        return (d + air + delay) / C

    # Fixed-point light times. The measured interval never sets an epoch.
    up = norm(q) / C
    for _ in range(4):
        lunar_point = shift(add(q, mirror), add(v, mirror_speed), up)
        bounce = add(earth(up), lunar_point)
        up = leg(launch, launch, bounce, lunar_point)
    duration = 2 * up
    for _ in range(4):
        site = shift(shift(launch, station_speed, duration), spin, duration**2 / 2)
        duration = up + leg(add(earth(duration), site), site, bounce, lunar_point)
    return 500 * C * duration / rate


def predictions(measurements, starts, geometry, steps=96, *, simple=False, one_start=False):
    """Compare only the lunar orbit. Share site, rotation and light propagation."""
    paired = zip(measurements, geometry, strict=True)

    def start_key(pair):
        return "2024-01" if one_start else pair[0].utc[:7]

    for month, items in groupby(paired, key=start_key):
        rows = list(items)
        if any(point.utc != g.utc for point, g in rows):
            raise ValueError("measurement and geometry time stamps differ")
        initial = dict(
            m=lunar.GM, x=[p[:3] for p in starts[month]], v=[p[3:] for p in starts[month]]
        )
        start = date.fromisoformat(month + "-01")
        # g.elapsed is measured from 00:00 TDB on the first of its month.
        dates = [
            g.elapsed + (date.fromisoformat(g.utc[:7] + "-01") - start).days * lunar.DAY
            for _, g in rows
        ]
        trajectories = lunar.sample(initial, dates, steps)
        for (point, g), (two, three) in zip(rows, trajectories, strict=True):
            jpl = g.moon[:3], g.moon[3:]
            try:
                pair = light_range(*two, g, point.pressure, simple=simple)
            except BelowHorizon:
                # The uncorrected two-body orbit eventually loses sight of
                # the target. Preserve this record for both other models.
                pair = None
            yield (
                pair,
                light_range(*three, g, point.pressure, simple=simple),
                light_range(*jpl, g, point.pressure, simple=simple),
            )


def write(measurements, starts, geometry):
    calculated = list(predictions(measurements, starts, geometry))
    annual = list(predictions(measurements, starts, geometry, one_start=True))
    payload = json.dumps(starts, separators=(",", ":"))
    samples = ",\n".join(json.dumps(g, separators=(",", ":")) for g in geometry)
    INPUTS.write_text(
        '{"initial":'
        + payload
        + ',\n"fields":'
        + json.dumps(Geometry._fields)
        + ',\n"samples":[\n'
        + samples
        + "\n]}\n",
        encoding="utf-8",
    )
    with RESULTS.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "launch_utc",
                "reflector_code",
                "round_trip_0.1ps",
                "pressure_hpa",
                "wavelength_nm",
                "earth_moon_m",
                "sun_earth_moon_m",
                "de440_m",
                "one_start_earth_moon_m",
                "one_start_sun_earth_moon_m",
            ]
        )
        for obs, model, year in zip(measurements, calculated, annual, strict=True):
            writer.writerow([*obs, *("" if v is None else f"{v:.3f}" for v in (*model, *year[:2]))])


def read_results(*, one_start=False):
    points, ranges = [], []
    with RESULTS.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        next(rows)
        for utc, target, ticks, p, w, two, three, de440, long_two, long_three in rows:
            obs = Observation(utc, int(target), int(ticks), float(p), float(w))
            if not (
                0 <= obs.target < len(TARGETS)
                and 2e13 < obs.ticks < 3e13
                and 0 < obs.pressure < 1200
            ):
                raise ValueError("invalid laser observation")
            points.append(obs)
            if one_start:
                two, three = long_two, long_three
            ranges.append((float(two) if two else None, float(three), float(de440)))
    return points, ranges


def read_geometry():
    data = json.loads(INPUTS.read_text(encoding="utf-8"))
    if tuple(data["fields"]) != Geometry._fields:
        raise ValueError("check geometry columns")
    return data["initial"], [Geometry(*row) for row in data["samples"]]


def residuals(measurements, ranges):
    return [
        tuple(x - obs.metres if x is not None else None for x in row)
        for obs, row in zip(measurements, ranges, strict=True)
    ]


def median_miss(rows):
    return tuple(
        statistics.median(map(abs, values)) if None not in values else None for values in zip(*rows)
    )


def guaranteed_wins(observations, results, allowance):
    """Fewest strict DE440 wins if each absolute miss can move by allowance metres.

    Compare in exact units of 1/(2*10^13) m, using the same millimetre
    precision for predictions as the CSV. See formal/Range.lean.
    """
    if not isinstance(allowance, int) or allowance < 0:
        raise ValueError("use a nonnegative whole number of metres")
    scale = 2 * 10**13
    wins = 0
    for p, (_, three, jpl) in zip(observations, results, strict=True):
        measured = p.ticks * 299792458
        three_miss = abs(round(three * 1000) * (scale // 1000) - measured)
        jpl_miss = abs(round(jpl * 1000) * (scale // 1000) - measured)
        wins += three_miss > jpl_miss + 2 * allowance * scale
    return wins


def report(observations, results):
    errors = residuals(observations, results)
    print(
        f"{len(errors)} normal points at Grasse on {len(set(x.utc[:10] for x in observations))} dates."
    )
    print("Equivalent one-way range residuals, metres")
    print("Model                  Median absolute        RMS")
    for model, med, series in zip(MODELS, median_miss(errors), zip(*errors)):
        if med is None:
            print(f"{model:23} {series.count(None)} below the horizon, no complete score")
        else:
            rms = math.sqrt(statistics.fmean(x * x for x in series))
            print(f"{model:23} {med:13.3f} {rms:13.3f}")
    print(
        "Smaller absolute error for DE440 than for three bodies:",
        sum(abs(j) < abs(b) for _, b, j in errors),
    )
    print("Minimum DE440 wins allowing 10 m per miss:", guaranteed_wins(observations, results, 10))
    for month in sorted({p.utc[:7] for p in observations}):
        sample = [e for e, p in zip(errors, observations) if p.utc.startswith(month)]
        print(
            month,
            len(sample),
            "points, median errors",
            *(f"{m:.3f}" if m is not None else "n/a" for m in median_miss(sample)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps-per-day", type=int, default=96)
    parser.add_argument(
        "--one-start",
        action="store_true",
        help="predict through the year from January 1 without monthly restarts",
    )
    parser.add_argument("--simple", action="store_true", help="use the geometric cross-check")
    args = parser.parse_args()
    observations, reference = read_results(one_start=args.one_start)
    starts, geometry = read_geometry()
    results = list(
        predictions(
            observations,
            starts,
            geometry,
            args.steps_per_day,
            simple=args.simple,
            one_start=args.one_start,
        )
    )
    report(observations, results)
    if not args.simple:
        differences = []
        for actual, stored in zip(results, reference, strict=True):
            for a, b in zip(actual, stored, strict=True):
                if (a is None) != (b is None):
                    parser.error("visibility differs from the archived calculation")
                if a is not None:
                    differences.append(abs(a - b))
        print(f"Maximum change from archived predictions {max(differences):.4f} m")
        if args.steps_per_day == 96 and max(differences) > 0.005:
            parser.error("frozen results differ from the current calculation")


if __name__ == "__main__":
    main()
