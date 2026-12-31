"""Recreate the turning-plane figure with the independent Python simulation."""

import math

import forced_motion as fm
import laser_check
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
    two, three, jpl = laser_check.median_miss(errors)
    print(rf"\def\readings{{{len(observations)}}}")
    print(rf"\def\earthonly{{{two/1000:,.0f}}}")
    print(rf"\def\withsun{{{three:.1f}}}")
    print(rf"\def\jplrange{{{jpl:.2f}}}")
    print(rf"\def\minwins{{{laser_check.guaranteed_wins(observations, estimates, 10)}}}")
    for col, key in [(1, "observed"), (2, "guarantee")]:
        print(rf"\def\{key}{{%")
        for row in rows[::steps//180]:
            print(f"({row[0]:.3f},{row[col]:.4f})")
        print("}")


if __name__ == "__main__":
    main()
