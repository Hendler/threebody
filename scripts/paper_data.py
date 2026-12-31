"""Regenerate the moving-plane plot, lunar table and first-day bounds."""

import json
import math

import forced_motion as fm
import jupiter_check
import laser_check
import omission
import planet_check
import triangle as tr


def track(case, steps):
    model = tr.model_for(case)
    run = tr.simulate(tr.State.from_model(model), case["duration"], steps)
    dt = case["duration"]/steps
    rows = []
    previous = None
    accumulated = minimum = 0.
    for t, state in run:
        sample = state.plane()
        if not rows:
            j = state.momentum()
            axis = tr.scale(j, 1/tr.norm(j))
        if not sample or not 0 < sample.floor <= sample.rate:
            raise ValueError("missing plane or speed below lower bound")
        if previous is not None:
            a = tr.dot(previous.line, sample.line)
            b = tr.dot(axis, tr.cross(previous.line, sample.line))
            turn = math.atan2(2*a*b, a*a-b*b)/2
            if not 0 < turn < .1:
                raise ValueError("unresolved line rotation")
            accumulated += turn
            minimum += (previous.floor+sample.floor)*dt/2
        rows.append((t, math.degrees(accumulated), math.degrees(minimum)))
        previous = sample
    return rows, state


def lunar_table():
    scores = json.loads(planet_check.SUMMARY.read_text())["stations"]
    totals = sum(row["count"] for row in scores["de440"]["monthly"].values())
    print(rf"\def\stationcount{{{totals:,}}}")
    print(r"\def\resultsrows{%")
    for station in planet_check.STATIONS:
        for source, title in (("de440", "DE440"), ("inpop21a", "INPOP21a")):
            row = scores[source]["monthly"][station]
            values = row["misses"]
            cells = [station, title, f"{row['count']}"]
            for name in ("three", "planets", "full", "reduced", "reference"):
                cell = f"{values[name]['median']:.3f}"
                cells.append(r"\textbf{" + cell + "}" if name == "reduced" else cell)
            print(" & ".join(cells) + r"\\")
    print("}")
    m = scores["de440"]["monthly"]["Grasse"]["misses"]
    print(rf"\def\compactrange{{{m['reduced']['median']:.3f}}}")
    print(rf"\def\publishedrange{{{m['reference']['median']:.3f}}}")
    for rule, name in (("monthly", "monthgap"), ("annual", "yeargap")):
        gap = max(site["rangeGap"]["maximum"] for src in scores.values() for site in src[rule].values())
        print(rf"\def\{name}{{{math.ceil(gap*1000)}}}")
    worst = max(omission.check().values())
    common = omission.micrometres(omission.L_CAP, omission.B_CAP, omission.E_CAP)
    if not worst <= common < 4:
        raise ValueError("recheck the Newtonian first-day bound")
    print(rf"\def\daylimit{{{math.ceil(common*1000)/1000:.3f}}}")


def jovian_table():
    data = json.loads(jupiter_check.RESULTS.read_text())
    scores = data["scores"]
    print(rf"\def\occultations{{{len(data['events'])}}}")
    print(rf"\def\dates{{{data['dates']}}}")
    print(r"\def\jovianrows{%")
    for key, label in (("twelve", "Drop three pairs"), ("center", "Copy the central pull"),
                       ("minimax", "Use the optimal constant"), ("six", "Calculate all 15 pairs"),
                       ("jpl", "JPL JUP365"), ("lainey", "Lainey V2.0")):
        row = scores[key]
        gap = "---" if key == "six" else f"{row['vsFull']['maximum']:.2f}"
        cells = [label, f"{row['miss']['median']:.2f}", f"{row['daily']:.2f}", gap]
        if key == "minimax":
            cells = [r"\textbf{" + cell + "}" for cell in cells]
        print(" & ".join(cells) + r"\\")
    print("}")
    ratio = data["maxInitialRatio"]
    print(rf"\def\centererror{{{100*ratio*(2+ratio):.4f}}}")
    print(rf"\def\scalederror{{{200*ratio/(1+ratio**2):.4f}}}")


def main():
    case = tr.presets()["tilt"]
    steps = math.ceil(case["duration"]*60)*8
    rows, last = track(case, steps)
    refined, _ = track(case, 2*steps)
    ref = fm.simulate_state(tr.model_for(case), case["duration"], 2160)
    discrepancy = max(math.dist(a, b) for a, b in zip(ref[0], last.bodies()[0]))
    if discrepancy >= .0001 or max(abs(a-b) for a,b in zip(rows[-1], refined[-1])) >= .01:
        raise ValueError("check simulated orbit convergence before publishing")
    print(rf"\def\sweep{{{rows[-1][1]:.1f}}}")
    print(rf"\def\sweepfloor{{{rows[-1][2]:.1f}}}")
    print(rf"\def\coarseSteps{{{steps}}}")
    observations, estimates = laser_check.read_results()
    errors = laser_check.residuals(observations, estimates)
    two, three, _ = laser_check.median_miss(errors)
    print(rf"\def\readings{{{len(observations)}}}")
    print(rf"\def\earthonly{{{two/1000:,.0f}}}")
    print(rf"\def\withsun{{{three:.2f}}}")
    lunar_table()
    jovian_table()
    for col, key in [(1, "observed"), (2, "guarantee")]:
        print(rf"\def\{key}{{%")
        for row in rows[::steps//180]:
            print(f"({row[0]:.3f},{row[col]:.4f})")
        print("}")


if __name__ == "__main__":
    main()
