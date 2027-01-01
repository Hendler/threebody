"""Replay two lunar ephemerides and both stations offline with Python and Node.

No optimization or fit. Only starting states, GM, model switches and
times cross the boundary into the integrator. See docs/planets.md.
"""

import argparse
import csv
from datetime import date
from itertools import groupby
import json
import math
from pathlib import Path
import statistics
import subprocess
from typing import NamedTuple

import laser_check as laser
import lunar_check as lunar
from planet_source import BODIES, DATA

SOLVER = Path(__file__).with_name("solar_system.js")
SUMMARY = DATA.with_name("lunar-comparison.json")
PAIRS = DATA.with_name("lunar-ranges.csv")
DAY = lunar.DAY
SOURCES = ("de440", "inpop21a")
STATIONS = ("Grasse", "Apache Point")
# Park et al. Table 2 and the INPOP21a SPICE .tpc file, km³/s².
# Earth in INPOP is the Earth-Moon total minus the Moon.
GM = {
    "de440": (lunar.GM[1], lunar.GM[2], lunar.GM[0], 22031.868551, 324858.592,
              42828.375816, 126712764.1, 37940584.8418, 5794556.4, 6836527.10058),
    "inpop21a": (403503.2357274567 - 4902.800138925028, 4902.800138925028,
                 132712440041.8453, 22031.78, 324858.592, 42828.375214,
                 126712764.8, 37940585.2, 5794548.6, 6836527.100580024),
}
STAGES = ("three", "planets", "earth", "gr", "full", "reduced")
FLAGS = dict(three=(), planets=(), earth=("earth",), gr=("earth", "gr"),
             full=("earth", "gr", "moon"), reduced=("earth", "gr", "moon", "reduced"))


class Reading(NamedTuple):
    site: str
    obs: laser.Observation
    geometry: laser.Geometry
    french: list


def load():
    raw = json.loads(DATA.read_text(encoding="utf-8"))
    if raw["bodies"] != list(BODIES):
        raise ValueError("check the order of solar system bodies")
    data, _ = laser.read_results()
    _, geo = laser.read_geometry()
    result = []
    for obs, g in zip(data, geo, strict=True):
        result.append(Reading(STATIONS[0], obs, g, raw["inpop_moon"][obs.utc]))
    for row in raw["apache"]:
        obs = laser.Observation(*row["observation"])
        g = laser.Geometry(*row["geometry"])
        result.append(Reading(STATIONS[1], obs, g, raw["inpop_moon"][obs.utc]))
    if any(x.obs.utc != x.geometry.utc for x in result):
        raise ValueError("measurement and geometry time stamps differ")
    return raw, sorted(result, key=lambda r: r.obs.utc)


def job(start, states, gm, epochs, stage, steps):
    # The Earth is moving. The Moon and Sun are the first two arrows.
    if stage in BODIES[3:]:
        ids = [0, 1, 2, BODIES.index(stage)]
        flags = ()
    else:
        ids = range(3 if stage == "three" else len(BODIES))
        flags = FLAGS[stage]
    return dict(states=[states[i] for i in ids], mu=[gm[i] for i in ids],
                j2000=(start - date(2000, 1, 1)).days - 0.5, epochs=epochs, steps=steps,
                options={k: True for k in flags})


def run(jobs):
    data = json.dumps(jobs, allow_nan=False)
    output = subprocess.run(["node", str(SOLVER)], input=data, text=True, check=True,
                            stdout=subprocess.PIPE, timeout=180)
    states = json.loads(output.stdout)
    for spec, samples in zip(jobs, states, strict=True):
        if len(spec["epochs"]) != len(samples):
            raise ValueError("missing prediction")
    return states


def january_jobs(raw, names, steps):
    start, _ = lunar.reference()
    states = [start["x"][i] + start["v"][i] for i in (1, 2, 0)] + raw["january_planets"]
    times = [i*DAY for i in range(1, 31)]
    return [job(date(2025, 1, 1), states, GM["de440"], times, stage, steps) for stage in names]


def january(raw, steps=192):
    names = (*STAGES, *BODIES[3:])
    forecasts = run(january_jobs(raw, names, steps))
    _, held = lunar.reference()
    # The browser can inspect the 3D residuals without rerunning 13 integrations.
    return {name: [[0, 0, 0]] + [[round((q[i]-p[i])*1000, 6) for i in range(3)]
                                 for q, p in zip(path, held, strict=True)]
            for name, path in zip(names, forecasts, strict=True)}


def predict(starts, gm, clock, stage, annual=False, steps=192):
    """The clock contains just (month, seconds since month start) pairs in TDB."""
    def key(t):
        return "2024-01" if annual else t[0]

    jobs = []
    for month, group in groupby(clock, key):
        start = date.fromisoformat(month + "-01")
        dates = [(date.fromisoformat(m + "-01") - start).days*DAY + t for m, t in group]
        jobs.append(job(start, starts[month], gm, dates, stage, steps))
    return [sample for group in run(jobs) for sample in group]


def ranges(readings, states):
    return [laser.light_range(s[:3], s[3:], r.geometry, r.obs.pressure)
            for r, s in zip(readings, states, strict=True)]


def statistics_for(readings, results, states, reference, full):
    stats = {}
    for site in STATIONS:
        ids = [i for i, r in enumerate(readings) if r.site == site]
        def errors(model):
            return [abs(results[model][i] - readings[i].obs.metres) for i in ids]
        def distribution(xs):
            xs = sorted(xs)
            return dict(median=statistics.median(xs), rms=math.sqrt(statistics.fmean(x*x for x in xs)),
                        p95=xs[math.ceil(.95*len(xs))-1], maximum=xs[-1])
        def gap(a, b):
            return distribution([abs(results[a][i]-results[b][i]) for i in ids])
        def position(other):
            return distribution([1000*math.dist(states[i][:3], other[i][:3]) for i in ids])
        stats[site] = dict(count=len(ids), dates=len({readings[i].obs.utc[:10] for i in ids}),
                           misses={model: distribution(errors(model)) for model in results},
                           rangeGap=gap("reduced", "reference"), positionGap=position(reference),
                           shortcutGap=gap("reduced", "full"), shortcutPosition=position(full))
    return stats


def compute(raw, readings, steps=192, verify_only=False):
    clock = [(r.obs.utc[:7], r.geometry.elapsed) for r in readings]
    summary = dict(steps=steps, january=january(raw, steps), stations={})
    table = [[r.site, r.obs.utc, r.obs.ticks] for r in readings]
    header = ["station", "launch_utc", "round_trip_0.1ps"]
    for source in SOURCES:
        reference = [r.geometry.moon if source == "de440" else r.french for r in readings]
        baseline = ranges(readings, reference)
        header.append(source+"_m")
        for row, value in zip(table, baseline, strict=True):
            row.append(value)
        panels = summary["stations"][source] = {}
        for rule in ("monthly", "annual"):
            results = dict(reference=baseline)
            paths = {}
            for stage in (("reduced",) if verify_only else STAGES):
                predicted = predict(raw[source], GM[source], clock, stage, rule=="annual", steps)
                results[stage] = ranges(readings, predicted)
                if stage in ("reduced", "full"):
                    paths[stage] = predicted
            header.append(source+"_"+rule+"_m")
            for row, value in zip(table, results["reduced"], strict=True):
                row.append(value)
            if not verify_only:
                panels[rule] = statistics_for(readings, results, paths["reduced"], reference, paths["full"])
            print(source, rule, "max range difference (m)",
                  f"{max(abs(a-b) for a,b in zip(results['reduced'], baseline, strict=True)):.6f}",
                  flush=True)
    return summary, header, table


def report(data):
    print("Median absolute range errors, metres. All ten-body runs use the same starting data per source.")
    print("Source   Start    Site         Three      Planets     Earth J2      + GR      + Moon     24 pairs    Source")
    for name, start in data["stations"].items():
        for rule, stations in start.items():
            for site, row in stations.items():
                print(f"{name:8} {rule:8} {site:13}",
                      *(f"{row['misses'][k]['median']:10.5f}" for k in (*STAGES, "reference")))
    print("Jan 31, 2025. Extra body or stage, shift from three bodies and distance from JPL, metres")
    cases = data["january"]
    for k in ("three", *BODIES[3:], *STAGES[1:]):
        vector = cases[k][-1]
        print(f"{k:9} {math.dist(vector, cases['three'][-1]):10.4f} {math.hypot(*vector):10.4f}")


def verify(header, rows):
    with PAIRS.open(newline="", encoding="utf-8") as stream:
        saved = csv.reader(stream)
        if next(saved) != header:
            raise ValueError("check range columns")
        worst = 0
        for actual, original in zip(rows, saved, strict=True):
            if list(map(str, actual[:3])) != original[:3]:
                raise ValueError("different measurement")
            worst = max(worst, *(abs(a-float(b)) for a,b in zip(actual[3:], original[3:], strict=True)))
    print(f"Maximum difference from archived ranges {worst:.7f} m")
    return worst


def check_summary(actual, reference):
    if isinstance(actual, dict):
        if actual.keys() != reference.keys():
            raise ValueError("summary keys differ")
        for key in actual:
            check_summary(actual[key], reference[key])
    elif isinstance(actual, list):
        for x, y in zip(actual, reference, strict=True):
            check_summary(x, y)
    elif not math.isclose(actual, reference, abs_tol=.0001, rel_tol=0):
        raise ValueError(f"summary differs from archive, {actual} vs {reference}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="rebuild all results and range pairs")
    action.add_argument("--all", action="store_true", help="also integrate every intermediate model")
    action.add_argument("--show", action="store_true", help="read the stored scores without integrating")
    action.add_argument("--timing", action="store_true", help="time five January runs in one Node process")
    p.add_argument("--steps-per-day", default=192, type=int)
    args = p.parse_args()
    if args.show:
        report(json.loads(SUMMARY.read_text(encoding="utf-8")))
        return
    if args.timing:
        names = ("three", "reduced", "full")
        jobs = january_jobs(load()[0], names, args.steps_per_day)
        output = subprocess.run(["node", str(SOLVER), "--timing"], check=True, text=True,
                                input=json.dumps(jobs), stdout=subprocess.PIPE, timeout=120)
        for name, times in zip(names, json.loads(output.stdout), strict=True):
            print(f"{name:10} {statistics.median(times):.1f} ms median", [round(x, 1) for x in times])
        return
    if args.write and args.steps_per_day != 192:
        p.error("use the standard step count for the published results")
    data, header, rows = compute(*load(), args.steps_per_day, not (args.all or args.write))
    if args.write:
        SUMMARY.write_text(json.dumps(data, allow_nan=False, indent=1)+"\n", encoding="utf-8")
        with PAIRS.open("w", newline="", encoding="utf-8") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(header)
            for row in rows:
                out.writerow([*row[:3], *(f"{v:.6f}" for v in row[3:])])
    if verify(header, rows) > .0001 and args.steps_per_day == 192:
        p.error("range predictions differ from the archive")
    if args.all and args.steps_per_day == 192:
        check_summary(data, json.loads(SUMMARY.read_text(encoding="utf-8")))
    if args.write or args.all:
        report(data)


if __name__ == "__main__":
    main()
