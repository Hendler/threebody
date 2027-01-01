"""Freeze the start on 2025-01-01 and compare thirty predicted Moon positions with JPL."""

import argparse
import csv
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request

import triangle as tr

FIXTURE = Path(__file__).resolve().parents[1] / "examples/horizons-2025.json"
# Published GM values in km³/s² from https://ssd.jpl.nasa.gov/astro_par.html
GM = (132712440041.279419, 398600.435507, 4902.800118)
DAY = 86400
WEIGHT = 1/(2-2**(1/3))
TARGETS = (("Sun", 10), ("Earth", 399), ("Moon", 301))


def url(number):
    params = dict(COMMAND=number, OBJ_DATA="NO", MAKE_EPHEM="YES", EPHEM_TYPE="VECTORS",
                  CENTER="500@0", START_TIME="2025-01-01", STOP_TIME="2025-01-31",
                  STEP_SIZE="1 d", REF_SYSTEM="ICRF", REF_PLANE="FRAME", OUT_UNITS="KM-S",
                  VEC_CORR="NONE", VEC_TABLE=2, CSV_FORMAT="YES", TIME_TYPE="TDB")
    return "https://ssd.jpl.nasa.gov/api/horizons.api?format=json&"+urllib.parse.urlencode(
        {key: f"'{value}'" for key, value in params.items()}, quote_via=urllib.parse.quote)


def read_table(data, name, number):
    text = data["result"]
    for tag in (f"Target body name: {name} ({number})", "Solar System Barycenter (0)", "DE441",
                "Output units    : KM-S", "GEOMETRIC cartesian states", "Reference frame : ICRF"):
        if tag not in text:
            raise ValueError(f"unexpected Horizons response for {name}, missing {tag}")
    table = text.split("$$SOE")[1].split("$$EOE")[0].strip()
    rows = []
    for i, row in enumerate(csv.reader(table.splitlines())):
        if float(row[0]) != 2460676.5+i:
            raise ValueError("unexpected epoch")
        vector = [float(x) for x in row[2:8]]
        if len(vector) != 6 or not all(map(math.isfinite, vector)):
            raise ValueError("invalid state")
        rows.append(vector)
    if len(rows) != 31:
        raise ValueError("expected 31 daily states")
    return rows


def extract(tables):
    earth, moon = tables[1:]
    return dict(source="NASA/JPL Horizons, DE441, ICRF, Solar System barycenter, geometric, km and km/s",
                start="2025-01-01 00:00 TDB",
                bodies=[name for name, _ in TARGETS],
                x=[b[0][:3] for b in tables], v=[b[0][3:] for b in tables],
                moon_from_earth_km=[list(tr.sub(m[:3], e[:3])) for e, m in zip(earth[1:], moon[1:])])


def reference():
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return dict(m=GM, x=data["x"], v=data["v"]), data["moon_from_earth_km"]


def sample(initial, epochs, steps_per_day=96):
    """Return Moon-from-Earth positions and velocities at given elapsed TDB seconds.

    Only the initial state enters the integration. Read fractional steps from
    the last grid state so sampling never changes any later prediction.
    """
    state = tr.State.from_model(tr.model_for(initial))
    mu = state.m[1]+state.m[2]
    if not isinstance(steps_per_day, int) or steps_per_day < 24:
        raise ValueError("use at least 24 steps per day")
    dt = DAY/steps_per_day
    weights = (WEIGHT, 1-2*WEIGHT, WEIGHT)

    def advance(current, span):
        r, v, q = current
        for weight in weights:
            h = span*weight
            q = q.step(h)
            v = tr.add(v, tr.scale(r, -h*.5*mu/tr.norm(r)**3))
            r = tr.add(r, tr.scale(v, h))
            v = tr.add(v, tr.scale(r, -h*.5*mu/tr.norm(r)**3))
        return r, v, q

    grid = state.edges[0], state.rates[0], state
    index = 0
    previous = 0
    for t in epochs:
        if not previous <= t <= 366*DAY:
            raise ValueError("use ordered epochs within a year of the start")
        while (index+1)*dt <= t:
            grid = advance(grid, dt)
            index += 1
        fraction = t-index*dt
        r, v, q = advance(grid, fraction) if fraction else grid
        yield (r, v), (q.edges[0], q.rates[0])
        previous = t


def predict(initial, steps_per_day=96):
    daily = sample(initial, (day*DAY for day in range(1, 31)), steps_per_day)
    return [(two[0], three[0]) for two, three in daily]


def errors(predicted, held_out):
    return [tuple(math.dist(p, q) for p in pair) for pair, q in zip(predicted, held_out, strict=True)]


def rms(errors):
    return tuple(math.sqrt(sum(e*e for e in column)/len(errors)) for column in zip(*errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps-per-day", type=int, default=96)
    parser.add_argument("--verify-source", action="store_true", help="compare fixture with three live JPL requests")
    args = parser.parse_args()
    if args.verify_source:
        tables = []
        for name, number in TARGETS:
            with urllib.request.urlopen(url(number), timeout=30) as stream:
                tables.append(read_table(json.load(stream), name, number))
        if extract(tables) != json.loads(FIXTURE.read_text(encoding="utf-8")):
            parser.error("Horizons data differ from the frozen January 2025 sample")
        print("JPL Horizons reference data match.")
    initial, held_out = reference()
    result = errors(predict(initial, args.steps_per_day), held_out)
    print("3D Moon position error relative to Earth, km")
    print("  days    Earth + Moon     with Sun")
    for day, (two, three) in enumerate(result, 1):
        print(f"{day:6} {two:15.4f} {three:12.4f}")
    print("   RMS %15.4f %12.4f" % rms(result))


if __name__ == "__main__":
    main()
