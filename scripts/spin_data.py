"""Generate the one-page paper's numbers and plotted data from the simulator."""

import math
from itertools import combinations

import camera_clock as camera
import perfect_spin
import spin_probe as probe


def main():
    epsilon, k, m = 1e-6, 1.0, probe.FINITE_JERK
    print(rf"\def\residualcap{{{m:g}}}")
    print(rf"\def\floorval{{{perfect_spin.SPEED:g}}}")
    examples = camera.examples()
    choices = list(combinations(camera.FRAMES, 5))
    if not all(any(camera.hides(row, times) for row in examples.values()) for times in choices):
        raise ValueError("missing a five-frame counterexample")
    bound = camera.six_bound()
    print(rf"\def\choices{{{len(choices)}}}")
    print(rf"\def\clockradius{{{bound.numerator}/{bound.denominator}}}")
    print(r"\def\spinrows{%")
    cases = [(r"Flat, $0.003$", "box", .003),
             (r"Triangle, $0.003\sqrt2$", "tent", .003*math.sqrt(2)),
             (r"Flat, $0.020$", "box", perfect_spin.DURATION)]
    for n, (label, shape, width) in enumerate(cases):
        plan = probe.schedule(k, epsilon, m, width, shape)
        if n < 2:
            blind = probe.moment_schedule(k, epsilon, m, .003**2/12, width/2)
            if math.dist(plan.times, blind.times) > 1e-14 or abs(plan.error-blind.error) > 1e-12:
                raise ValueError("short-pulse rule and full-profile schedules disagree")
        values = []
        for sign in (1, -1):
            true = probe.actual_rate(sign, k, True, width, shape)
            values.append(plan.estimate(probe.readings(plan, sign, air=True)))
            if abs(values[-1]-true) > plan.error or (abs(values[-1]) > plan.error) != (n < 2):
                raise ValueError("unexpected result in the paper experiment")
        # Outward rounding for the guarantee. The estimates and times are approximate.
        bound = math.ceil(plan.error*10000)/10000
        print(rf"{label} & {plan.near:.6f} & {plan.far:.6f} & "
              rf"${values[0]:+.4f}$ & ${values[1]:+.4f}$ & {bound:.4f} \\")
    print("}")

    # Dimensionless lower-bound curve for the flat member of the matched pair.
    plan = probe.schedule(k, epsilon, m, cases[0][2])
    h = plan.scale
    a, b, d = plan.near/h, plan.far/h, plan.duration/(2*h)
    print(rf"\def\inneroffset{{{a:.8f}}}\def\outeroffset{{{b:.8f}}}")
    print(rf"\def\halfwidth{{{d:.8f}}}")
    print(r"\def\wavepoints{%")
    for i in range(-80, 81):
        x = b*i/80
        g = probe.extremal(x, d)[0]
        if abs(g) > 1+1e-12:
            raise ValueError("curve exceeds the sensor envelope")
        print(f"({x:.7f},{g:.7f})")
    print("}")


if __name__ == "__main__":
    main()
