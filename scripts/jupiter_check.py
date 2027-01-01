"""Compare seven months of predicted Io–Europa separations to PHEMU15."""

import argparse
from datetime import date
from itertools import groupby
import json
import math
import statistics

from jupiter_source import C, DATA, SPAN
from planet_check import run

MAS = 3600000*180/math.pi
RESULTS = DATA.with_name("jupiter-scores.json")
GM = [126686531.9, 5959.91547, 3202.71210, 9887.83275, 7179.28340, 132712440041.279419]


def direction(ray, light, sat, retard=True):
    """Direction at reception. Both satellites' states refer to the same epoch."""
    x = [a+b for a,b in zip(ray[:3], sat[:3], strict=True)]
    v = [a+b for a,b in zip(ray[3:], sat[3:], strict=True)]
    # Near the common light-time epoch, the residual delay is at most 2.3 s.
    # Include local Kepler acceleration. Positions are km, times are seconds.
    g = -GM[0]/math.hypot(*sat[:3])**3
    r = x
    if retard:
        for _ in range(4):
            dt = light - math.hypot(*r)/C
            r = [x[i]+dt*(v[i]+dt*g*sat[i]/2) for i in range(3)]
    return math.atan2(r[1],r[0]), math.atan2(r[2],math.hypot(*r[:2]))


def apparent(obs, states, retard=True):
    """Sky offset of the foreground moon from the other one, in mas."""
    a,b = (direction(obs["ray"], obs["light"], s, retard) for s in states)
    if obs["pair"] == "2o1":
        a,b = b,a
    elif obs["pair"] != "1o2":
        raise ValueError("expected an Io–Europa occultation")
    dx = math.remainder(a[0]-b[0], math.tau)*math.cos((a[1]+b[1])/2)
    return dx*MAS, (a[1]-b[1])*MAS


PLAYBACK = ('twelve', 'minimax', 'six')

# Jupiter first. By placing the Sun fourth we can keep all solar pairs
# while testing omission of only the Ganymede–Callisto link.
SYSTEMS = {
    "three":  ([0,1,2], 3, False),
    "shape":  ([0,1,2], 3, True),
    "five":   ([0,1,2,3,4], 5, True),
    "six":    ([0,1,2,5,3,4], 6, True),
    "twelve": ([0,1,2,5,3,4], 3, True),
    "center": ([0,1,2,5,3,4], 3, True),
    "minimax": ([0,1,2,5,3,4], 3, True),
    "fourteen": ([0,1,2,5,3,4], 4, True),
}


def jobs(starts, clock, stage, steps):
    ids, core, figure = SYSTEMS[stage]
    for month, points in groupby(clock, key=lambda x: x[0]):
        states = [[0]*6] + starts[month]
        epoch = (date.fromisoformat(month+"-01")-date(2000,1,1)).days - .5
        yield dict(states=[states[i] for i in ids], mu=[GM[i] for i in ids], j2000=epoch,
                   epochs=[t for _,t in points], steps=steps,
                   options=dict(jupiter=True, core=core, figure=figure,
                                share=stage if stage in ('center', 'minimax') else None))


def predict(starts, clock, stage, steps):
    paths = run(list(jobs(starts, clock, stage, steps)))
    return [[x[:6],x[6:]] for path in paths for x in path]


def compute(data, steps=384, stages=SYSTEMS):
    rows = data["observations"]
    clock = [(r["utc"][:7], r["elapsed"]) for r in rows]
    observed = [[1000*x for x in r["xy"]] for r in rows]
    results, clips = {}, {}
    for name in stages:
        # Combine the requested times for this model in chronological order.
        # Off-grid samples use a temporary RK4 step and do not reset the orbit.
        times = set(clock)
        if name in PLAYBACK:
            times.update((o["utc"][:7], e["elapsed"]) for o in rows for e in o["frames"])
        ordered = sorted(times)
        states = dict(zip(ordered, predict(data["starts"], ordered, name, steps), strict=True))
        results[name] = [apparent(o, states[key]) for o,key in zip(rows,clock,strict=True)]
        if name in PLAYBACK:
            clips[name] = []
            for o in rows:
                segment = [apparent({**e, "pair": o["pair"]}, states[o["utc"][:7],e["elapsed"]])
                           for e in o["frames"]]
                clips[name].append([[round(x, 5) for x in p] for p in segment])
    results["jpl"] = [apparent(r, r["jpl"]) for r in rows]
    results["lainey"] = [[1000*(x-d) for x,d in zip(r["xy"],r["residual"],strict=True)] for r in rows]
    return observed, results, clips


def distribution(xs):
    ordered = sorted(xs)
    return dict(median=statistics.median(ordered), p95=ordered[math.ceil(.95*len(xs))-1],
                maximum=ordered[-1])


def summarize(data, obs, models, clips):
    rows = data["observations"]
    dates = sorted({o["utc"][:10] for o in rows})
    def gaps(a, b):
        return [math.dist(u, v) for u,v in zip(a,b,strict=True)]
    result = {}
    for name, series in models.items():
        misses = gaps(series, obs)
        daily = [statistics.median(d for d, r in zip(misses, rows, strict=True)
                                   if r["utc"].startswith(day)) for day in dates]
        result[name] = dict(miss=distribution(misses), daily=statistics.median(daily),
                            vsFull=distribution(gaps(series, models["six"])),
                            vsJPL=distribution(gaps(series, models["jpl"])))
    events = []
    for i, r in enumerate(rows):
        # Apparent radii in mas at the common Jupiter distance. They are
        # for the schematic only and never enter the comparison.
        distance = math.hypot(*r["ray"][:3])
        radii = [round(math.asin(x/distance)*MAS, 2) for x in (1821.49, 1560.8)]
        events.append(dict(utc=r["utc"], site=r["station"], front=int(r["pair"][0]),
                           radii=radii, edges={key: v[i] for key,v in clips.items()},
                           xy=[round(x, 1) for x in obs[i]],
                           forecasts={key: [round(x, 5) for x in series[i]]
                                      for key, series in models.items()}))
    outer = max(max(math.hypot(*s[:3]) for s in v[2:4])/math.hypot(*v[4][:3])
                for v in data["starts"].values())
    return dict(span=SPAN, scores=result, events=events, dates=len(dates), maxInitialRatio=outer)


def report(data):
    print(f"{len(data['events'])} offsets, {data['dates']} dates, monthly starts. All angles in mas.")
    print("Model        Median miss  Date median   P95 miss  Max to 15 pairs  Median to JPL")
    for name, entry in data["scores"].items():
        print(f"{name:11} {entry['miss']['median']:12.4f}  {entry['daily']:11.4f}",
              f"{entry['miss']['p95']:10.4f} {entry['vsFull']['maximum']:16.4f}",
              f"{entry['vsJPL']['median']:14.4f}")
    r = data["maxInitialRatio"]
    print(f"Largest initial radius ratio {r:.7f}. Single-field relative bound {2*r/(1+r*r):.6%}.")


def compare(actual, saved, tolerance):
    if actual["dates"] != saved["dates"] or actual["scores"].keys() != saved["scores"].keys():
        raise ValueError("changed sample or models")
    largest = 0
    for row, ref in zip(actual["events"], saved["events"], strict=True):
        for key in ("utc", "site", "front", "radii", "xy"):
            if row[key] != ref[key]:
                raise ValueError("changed event " + key)
        for key, forecast in row["forecasts"].items():
            largest = max(largest, math.dist(forecast, ref["forecasts"][key]))
        for name, pair in row["edges"].items():
            for a, b in zip(pair, ref["edges"][name], strict=True):
                largest = max(largest, math.dist(a,b))
    print(f"Largest change of an archived sky offset: {largest:.6f} mas")
    if largest > tolerance:
        raise ValueError("check Jupiter integration against archived offsets")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="rebuild the checked-in replay")
    mode.add_argument("--show", action="store_true", help="inspect archived scores without Node")
    p.add_argument("--steps-per-day", type=int, default=384)
    args = p.parse_args()
    if args.show:
        report(json.loads(RESULTS.read_text()))
        return
    if args.write and args.steps_per_day != 384:
        p.error("use the default resolution for the archived replay")
    data = json.loads(DATA.read_text())
    records = summarize(data, *compute(data, args.steps_per_day))
    if args.write:
        RESULTS.write_text(json.dumps(records, allow_nan=False, separators=(",", ":"))+"\n")
    compare(records, json.loads(RESULTS.read_text()), .0002 if args.steps_per_day == 384 else math.inf)
    report(records)


if __name__ == "__main__":
    main()
