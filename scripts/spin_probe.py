"""Read signed angular speed from four angle samples around one radial push.

Dimensionless units. The push moves B away from A.
The observer knows k, the absolute angle error ε and a bound M on the
rate of change of the residual angular acceleration. The estimator does not need a force model.
"""

import argparse
from dataclasses import replace
import math

import forced_motion as fm
from angle_recovery import extremal, fixed_rate, moment_schedule, schedule


ROOT3 = math.sqrt(3)
# Proven for both demo environments on [-0.05, 0.05]. See docs/pulse-physics.md.
JERK = 108.0
FINITE_JERK = 144.0
MAX_DURATION = 0.024
WINDOW = 0.05
MAX_KICK = 1.5
DEFAULT_NOISE = 1.0  # microradians


def system(spin, kick=0.0, air=False):
    """The state at the start of the push, in the x,z plane. B is pushed away from A."""
    if spin not in (-1, 1) or not 0 <= kick <= MAX_KICK:
        raise ValueError("expected spin ±1 and a demo kick from 0 to 1.5")
    triangle = ((-0.5, -ROOT3/6), (0.5, -ROOT3/6), (0.0, ROOT3/3))
    bodies = tuple(
        fm.Body(1/3, (x, 0, z), (-spin*z + (kick if i == 1 else 0), 0, spin*x),
                drag=(0.10, 0.16, 0.08)[i] if air else 0,
                lift=(0.02, 0.015, 0.03)[i] if air else 0)
        for i, (x, z) in enumerate(triangle)
    )
    if air:
        return fm.Model(bodies, wind=(0.32, 0, 0), shear=0.15, offset=1.2,
                        gradient=(0.1, 0, -0.2))
    return fm.Model(bodies)


def radial_push(kick, duration, profile="box", start=0.0):
    """The solver calls this only during the push. start is relative to its midpoint."""
    if not duration > 0 or profile not in ("box", "tent"):
        raise ValueError("expected a positive duration and box or tent profile")

    def apply(time, p, _v):
        scale = kick/duration
        if profile == "tent":
            scale *= 2*max(0, 1-2*abs(start+time)/duration)
        return fm.ZERO, tuple(scale*(b-a) for a, b in zip(p[0], p[1])), fm.ZERO
    return apply


def state(time, spin, kick, air=False, steps=16, duration=0.0, profile="box"):
    """Start at −duration/2. Split every step sequence at pulse boundaries."""
    if not 0 <= duration <= MAX_DURATION or profile not in ("box", "tent"):
        raise ValueError("use a box or tent with demo duration from 0 to 0.024")
    if not 0 <= kick <= MAX_KICK:
        raise ValueError("use a demo kick from 0 to 1.5")
    if duration == 0:
        model = system(spin, kick if time >= 0 else 0, air)
        return fm.simulate_state(model, abs(time), steps, backward=time < 0)
    elapsed = time + duration/2
    model = system(spin, air=air)
    if elapsed <= 0:
        return fm.simulate_state(model, -elapsed, steps, backward=True)
    # Split at the apex of the tent as well as the two edges.
    start = -duration/2
    for end in ([0, duration/2] if profile == "tent" else [duration/2]):
        p, v = fm.simulate_state(model, min(time, end)-start, steps,
                                 feedback=radial_push(kick, duration, profile, start))
        if time <= end:
            return p, v
        bodies = tuple(replace(b, pos=x, vel=u) for b, x, u in zip(model.bodies, p, v))
        model = replace(model, bodies=bodies)
        start = end
    return fm.simulate_state(model, time-start, steps)


def positions(time, spin, kick, air=False, steps=16, duration=0.0, profile="box"):
    return state(time, spin, kick, air, steps, duration, profile)[0]


def actual_rate(spin, kick, air=False, duration=0.0, profile="box"):
    """Signed angular speed of AB at the center of the push."""
    p, v = state(0, spin, kick, air, 32, duration, profile)
    x, _, z = (b-a for a, b in zip(*p[:2]))
    vx, _, vz = (b-a for a, b in zip(*v[:2]))
    return (x*vz-z*vx)/(x*x+z*z)


def angle(points):
    """Interior angle at A from the three measured lengths."""
    a, b, c = points
    p, q, r = math.dist(a, b), math.dist(a, c), math.dist(b, c)
    if min(p, q, r) <= 0:
        raise ValueError("coincident bodies")
    cosine = (p*p + q*q - r*r) / (2*p*q)
    if not -1 < cosine < 1:
        raise ValueError("angle requires a noncollinear triangle")
    return math.acos(cosine)


def readings(plan, spin, air=False, steps=16):
    minimum = FINITE_JERK if plan.duration else JERK
    if plan.far > WINDOW or plan.jerk < minimum:
        raise ValueError(f"demo requires samples within ±0.05 and jerk bound at least {minimum:g}")
    return tuple(angle(positions(t, spin, plan.kick, air, steps, plan.duration, plan.profile))
                 for t in plan.times)


def witness_state(time, spin, plan):
    """Two physical paths that can report 90° forever under the noise cap.

    A stays at the origin. B moves on straight lines outside the push.
    C stays one unit from A with an angle following the extremal cubic.
    Ordinary accelerations are continuous across zero. Values at zero are
    post-kick. Use the optimal plan, independent of any camera frame grid.
    """
    if spin not in (-1, 1) or plan.kick <= 0:
        raise ValueError("expected spin ±1 and a positive kick")
    h, delta = plan.scale, plan.duration/2
    omega = spin * schedule(plan.kick, plan.epsilon, plan.jerk, plan.duration, plan.profile).error
    b_acc = fm.ZERO
    if delta and plan.profile == "tent":
        # A continuous pulse can be cancelled by continuous background forces.
        # The angular trace at C still exhausts the permitted residual budget.
        x, z, vx, vz = 1, omega*time, 0, omega
        thrust = plan.kick/delta*max(0, 1-abs(time)/delta)
        b_acc = (-thrust*x, 0, -thrust*z)
    elif delta:
        # During the physical pulse B satisfies B'' = (k / duration)*B.
        # Continue on straight tangent lines on either side of the pulse.
        rate = math.sqrt(plan.kick/plan.duration)
        u = min(delta, max(-delta, time))
        ch, sh = math.cosh(rate*u), math.sinh(rate*u)
        vx, vz = rate*sh, omega*ch
        x, z = ch + (time-u)*vx, omega*sh/rate + (time-u)*vz
    else:
        vx, vz = (plan.kick if time >= 0 else 0), omega
        x, z = 1 + vx*time, omega*time
    g, dg, ddg = extremal(time/h, delta/h, plan.profile)
    return oriented_triangle(x, z, vx, vz, b_acc, omega, spin*plan.epsilon*g,
                             spin*plan.epsilon*dg/h, spin*plan.epsilon*ddg/h**2)


def oriented_triangle(x, z, vx, vz, b_acc, omega, offset, rate, curvature):
    """Lift an angle jet about π/2 to physical positions, velocities and forces.

    B follows a radial-force path with conserved angular momentum omega.
    The angle at A is supplied independently. C stays one unit from A.
    """
    r2 = x*x + z*z
    # The polar angle of B has velocity omega/r² on every segment.
    phase = math.atan2(z, x) + math.pi/2 + offset
    speed = omega/r2 + rate
    accel = -2*omega*(vx*x + vz*z)/r2**2 + curvature
    c, s = math.cos(phase), math.sin(phase)
    p = (fm.ZERO, (x, 0, z), (c, 0, s))
    v = (fm.ZERO, (vx, 0, vz), (-s*speed, 0, c*speed))
    # Ordinary acceleration. The simulator adds the prescribed pulse separately.
    a = (fm.ZERO, b_acc, (-c*speed**2 - s*accel, 0, -s*speed**2 + c*accel))
    return p, v, a


def witness_trial(spin, plan, backward=False):
    """Return a Newtonian initial state and continuous external accelerations."""
    p, v, _ = witness_state(0, spin, plan)
    if backward and not plan.duration:
        v = (v[0], (0, 0, v[1][2]), v[2])
    model = fm.Model(tuple(fm.Body(1/3, x, u) for x, u in zip(p, v)))

    def input_at(t):
        pos, vel, acc = witness_state(t, spin, plan)
        gravity = fm.accelerations(model, pos, vel)
        return tuple(tuple(a - g for a, g in zip(row, forces))
                     for row, forces in zip(acc, gravity))

    return model, input_at


def describe(plan, angles):
    value = plan.estimate(angles)
    lower, upper = value-plan.error, value+plan.error
    sign = "toward AC" if lower > 0 else "away from AC" if upper < 0 else "sign unresolved"
    return f"{value:+.6f} rad/time, interval [{lower:+.6f}, {upper:+.6f}], {sign}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kick", type=float, default=1.0, help="fractional radial kick rate k")
    parser.add_argument("--noise", type=float, default=DEFAULT_NOISE,
                        help="absolute sensor error in microradians (default 1)")
    parser.add_argument("--duration", type=float, default=0, help="full pulse width (0 for an impulse)")
    parser.add_argument("--profile", choices=["box", "tent"], default="box",
                        help="rectangular or triangular push of the same integrated strength")
    parser.add_argument("--variance", type=float,
                        help="use the timing variance of your own short push with --angles and --duration")
    parser.add_argument("--jerk", type=float, help="residual angular jerk limit (108 or 144 by default)")
    parser.add_argument("--rate", type=int, help="limit sample times to a fixed camera rate (40 to 2000)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--air", action="store_true", help="include wind, drag and thermal lift")
    source.add_argument("--angles", type=float, nargs=4, metavar=("EARLY", "BEFORE", "AFTER", "LATE"),
                        help="use your own four measured radians at the scheduled times")
    args = parser.parse_args()
    try:
        jerk = (FINITE_JERK if args.duration else JERK) if args.jerk is None else args.jerk
        params = args.kick, args.noise * 1e-6, jerk
        if args.variance is not None:
            if args.air or args.rate is not None or args.profile != "box":
                parser.error("--variance chooses its own timing and gain. Omit --air, --rate and --profile.")
            plan = moment_schedule(*params, args.variance, args.duration/2)
        elif args.rate is None:
            plan = schedule(*params, args.duration, args.profile)
        else:
            plan = fixed_rate(*params, args.rate, duration=args.duration, profile=args.profile)
        if args.angles is not None:
            results = [("Measured", describe(plan, args.angles))]
        elif args.variance is not None:
            results = []
        else:
            results = []
            for spin in (1, -1):
                true = actual_rate(spin, args.kick, args.air, args.duration, args.profile)
                results.append((f"True rate {true:+.6f}", describe(plan, readings(plan, spin, args.air))))
    except (ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    print("Read θ = ∠BAC at", ", ".join(f"{t:+.10g}" for t in plan.times))
    print(f"Worst-case angular speed error ≤ {plan.error:.8g} rad/time.")
    for name, result in results:
        print(f"{name}   {result}")
    if not results:
        print("Repeat with --angles followed by the four observed radians in time order.")
    print("Bound assumes the stated angular jerk and error limits, excluding numerical error.")


if __name__ == "__main__":
    main()
