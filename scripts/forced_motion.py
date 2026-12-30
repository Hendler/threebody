"""Newtonian point masses in a prescribed environment, G = 1.

Wind and the temperature anomaly refer to the supplied coordinate frame.
Lift is a calibrated vertical acceleration per unit anomaly, a simple proxy
with no fluid dynamics or heat transfer. Bias and disturbances are accelerations.
"""

from dataclasses import dataclass
from itertools import combinations
import math


Vector = tuple[float, float, float]
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Body:
    mass: float
    pos: Vector
    vel: Vector
    drag: float = 0.0
    lift: float = 0.0
    bias: Vector = ZERO


@dataclass(frozen=True)
class Model:
    bodies: tuple[Body, ...]
    wind: Vector = ZERO
    shear: float = 0.0
    offset: float = 0.0
    gradient: Vector = ZERO


def _number(value, name):
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be a finite number")


def _vector(row, name):
    if not isinstance(row, (list, tuple)) or len(row) != 3:
        raise ValueError(f"{name} must have three components")
    return tuple(_number(x, name) for x in row)


def _vectors(rows, n, name):
    if not isinstance(rows, (list, tuple)) or len(rows) != n:
        raise ValueError(f"{name} must supply one vector per body")
    return tuple(_vector(row, name) for row in rows)


def _check_keys(row, allowed, where):
    for key in row:
        if key not in allowed:
            raise ValueError(f"unknown {where} field {key!r}")


def parse(data):
    """Read an initial-condition JSON object without translating or boosting it."""
    rows = data.get("bodies") if isinstance(data, dict) else None
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("expected a nonempty bodies array")
    _check_keys(data, {"bodies", "environment", "barycentric"}, "input")
    env = data.get("environment", {})
    if not isinstance(env, dict):
        raise ValueError("environment must be an object")
    _check_keys(env, {"wind", "shear", "gradient", "offset"}, "environment")
    bodies = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each body must be an object")
        _check_keys(row, {"pos", "vel", "mass", "charge", "drag", "lift", "bias"}, "body")
        if _number(row.get("charge", 0), "charge") != 0:
            raise ValueError("expected uncharged bodies")
        mass = _number(row.get("mass"), "mass")
        drag = _number(row.get("drag", 0), "drag")
        if mass <= 0 or drag < 0:
            raise ValueError("mass must be positive and drag nonnegative")
        bodies.append(Body(mass, _vector(row.get("pos"), "pos"), _vector(row.get("vel"), "vel"),
                           drag, _number(row.get("lift", 0), "lift"),
                           _vector(row.get("bias", ZERO), "bias")))
    if len({b.pos for b in bodies}) != len(bodies):
        raise ValueError("collision at the initial time")
    return Model(tuple(bodies), _vector(env.get("wind", ZERO), "wind"),
                 _number(env.get("shear", 0), "shear"), _number(env.get("offset", 0), "offset"),
                 _vector(env.get("gradient", ZERO), "gradient"))


def accelerations(model, positions, velocities):
    """Nominal acceleration, including mutual gravity and all prescribed terms."""
    n = len(model.bodies)
    positions = _vectors(positions, n, "positions")
    velocities = _vectors(velocities, n, "velocities")
    result = []
    for b, p, v in zip(model.bodies, positions, velocities):
        wind = (model.wind[0] + model.shear * p[2], model.wind[1], model.wind[2])
        theta = model.offset + sum(g * x for g, x in zip(model.gradient, p))
        a = [bias + b.drag * (w - u) for bias, w, u in zip(b.bias, wind, v)]
        a[2] += b.lift * theta
        result.append(a)
    for i, j in combinations(range(n), 2):
        distance = math.dist(positions[i], positions[j])
        if distance == 0:
            raise ValueError("collision during integration")
        for k in range(3):
            direction = (positions[j][k] - positions[i][k]) / distance
            result[i][k] += model.bodies[j].mass * direction / distance / distance
            result[j][k] -= model.bodies[i].mass * direction / distance / distance
    return _vectors(result, n, "acceleration")


def simulate_state(model, horizon, steps=100, disturbance=None, *, backward=False, feedback=None):
    """Return positions and velocities after fixed-step RK4 integration.

    Optional disturbance(t) and feedback(t, positions, velocities) supply
    additional accelerations at every RK stage. With backward=True solve
    from zero to -horizon, including negative stage times.
    """
    horizon = _number(horizon, "horizon")
    if horizon < 0 or type(steps) is not int or steps < 1:
        raise ValueError("expected a nonnegative horizon and a positive integer step count")
    if disturbance is not None and not callable(disturbance):
        raise ValueError("disturbance must be callable")
    if feedback is not None and not callable(feedback):
        raise ValueError("feedback must be callable")
    n = len(model.bodies)
    state = tuple(b.pos for b in model.bodies) + tuple(b.vel for b in model.bodies)
    if horizon == 0:
        return state[:n], state[n:]
    dt = (-horizon if backward else horizon) / steps

    def shift(initial, slope, scale):
        return tuple(tuple(x + scale * v for x, v in zip(row, rate))
                     for row, rate in zip(initial, slope))

    def derivative(t, values):
        p, v = values[:n], values[n:]
        a = accelerations(model, p, v)
        if disturbance is not None:
            a = shift(a, _vectors(disturbance(t), n, "disturbance"), 1)
        if feedback is not None:
            a = shift(a, _vectors(feedback(t, p, v), n, "feedback"), 1)
        return v + a

    for i in range(steps):
        k1 = derivative(i * dt, state)
        k2 = derivative((i + 0.5) * dt, shift(state, k1, dt / 2))
        k3 = derivative((i + 0.5) * dt, shift(state, k2, dt / 2))
        k4 = derivative((i + 1) * dt, shift(state, k3, dt))
        slope = (tuple(a + 2 * b + 2 * c + d for a, b, c, d in zip(*rows))
                 for rows in zip(k1, k2, k3, k4))
        state = shift(state, slope, dt / 6)
    final = _vectors(state, 2 * n, "final state")
    if len(set(final[:n])) != n:
        raise ValueError("collision at final time")
    return final[:n], final[n:]


def simulate(model, horizon, steps=100, disturbance=None):
    """Return only the final positions."""
    return simulate_state(model, horizon, steps, disturbance)[0]
