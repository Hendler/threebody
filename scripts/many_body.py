"""Two motions with identical initial squared distances, rates and second derivatives.

All masses and G are one. At t=0 every vector between bodies rotates with
angular velocity ±z, so all distance rates vanish and accelerations rotate
at that instant too. Thus (AB²)''' = 4 (v_B - v_A) · (a_B - a_A).
Only C contributes to the y component of that acceleration difference.
"""

import argparse
from itertools import combinations


JERK_GAP = 16 * (5**-1.5 - 2**-3)  # positive spin minus negative spin


def initial(n, spin):
    if n < 3 or spin not in (-1, 1):
        raise ValueError("expected at least three bodies and spin ±1")
    positions = [(0, 0, 0), (1, 0, 0), (0, 2, 0)]
    positions.extend((0, 0, j) for j in range(1, n - 2))
    velocities = [(-spin * y, spin * x, 0) for x, y, _ in positions]
    return positions, velocities


def accelerations(positions):
    result = [[0.0] * 3 for _ in positions]
    for i, j in combinations(range(len(positions)), 2):
        r = [b - a for a, b in zip(positions[i], positions[j])]
        inverse_cube = sum(x * x for x in r) ** -1.5
        for k, x in enumerate(r):
            result[i][k] += x * inverse_cube
            result[j][k] -= x * inverse_cube
    return result


def advance(values, rates, dt):
    return [tuple(x + dt * v for x, v in zip(row, rate)) for row, rate in zip(values, rates)]


def simulate(n, spin, time=0.1, steps=100):
    """Velocity Verlet with every body free to move."""
    if steps < 1:
        raise ValueError("expected a positive step count")
    dt = time / steps
    positions, velocities = initial(n, spin)
    acc = accelerations(positions)
    for _ in range(steps):
        velocities = advance(velocities, acc, dt / 2)
        positions = advance(positions, velocities, dt)
        acc = accelerations(positions)
        velocities = advance(velocities, acc, dt / 2)
    return positions


def ab_squared(positions):
    return sum((b - a) ** 2 for a, b in zip(positions[0], positions[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("N", nargs="?", type=int, default=4, help="body count, 3 to 32")
    n = parser.parse_args().N
    if not 3 <= n <= 32:
        parser.error("use 3 to 32 bodies for this small demo")
    plus, minus = (ab_squared(simulate(n, spin)) for spin in (1, -1))
    print(f"N={n}, unit masses, G=1. Differences are positive spin minus negative spin.")
    print("All pairs agree in squared distance and its first two derivatives at t=0.")
    print(f"The AB² third derivative gap at t=0 is 16(5^(-3/2) - 1/8) = {JERK_GAP:.10f}.")
    print(f"At t=0.1 the two AB² values are {plus:.10f} and {minus:.10f} (gap {plus - minus:+.10f}).")


if __name__ == "__main__":
    main()
