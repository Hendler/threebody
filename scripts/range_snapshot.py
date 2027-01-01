"""Recover pairwise squared distances and two derivatives from four moving anchors.

Let r_i = x_i - x_0 and R = [r_1 r_2 r_3]. The cosine rule gives both
G = RᵀR and g_i = Rᵀr_i, including their first two derivatives. Solve
G c_i = g_i and its two derivatives for coordinates in the moving basis.
Then |x_i - x_j|² = (g_i - g_j)·(c_i - c_j). No force model is needed.
"""

from collections.abc import Mapping
from itertools import combinations
from math import isfinite, sqrt


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _solve_for(G):
    # Cholesky factorization checks that the anchor tetrahedron is realizable.
    L = [[0.0] * 3 for _ in G]
    for i in range(3):
        for j in range(i + 1):
            entry = G[i][j] - _dot(L[i], L[j])
            if i == j:
                if not isfinite(entry) or entry <= 0:
                    raise ValueError("anchors must form a noncoplanar tetrahedron")
                L[i][i] = sqrt(entry)
            else:
                L[i][j] = entry / L[j][j]

    def solve(rhs):
        x = [0.0] * 3
        for i in range(3):
            x[i] = (rhs[i] - _dot(L[i], x)) / L[i][i]
        for i in reversed(range(3)):
            x[i] = (x[i] - sum(L[j][i] * x[j] for j in range(i + 1, 3))) / L[i][i]
        return x

    norm = max(sum(map(abs, row)) for row in G)
    inverse_norm = max(sum(map(abs, solve(row))) for row in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    condition = norm * inverse_norm
    if not isfinite(condition) or condition > 1e6:
        raise ValueError("ill-conditioned anchor geometry, choose a better-spaced tetrahedron")
    return solve


def _coordinates(g, solve, rate, second):
    c = solve(g[0])
    dc = solve([g[1][k] - _dot(rate[k], c) for k in range(3)])
    ddc = solve([g[2][k] - _dot(second[k], c) - 2 * _dot(rate[k], dc) for k in range(3)])
    return c, dc, ddc


def _squared(g, c):
    return (
        _dot(g[0], c[0]),
        _dot(g[1], c[0]) + _dot(g[0], c[1]),
        _dot(g[2], c[0]) + 2 * _dot(g[1], c[1]) + _dot(g[0], c[2]),
    )


def _difference(a, b):
    return [[x - y for x, y in zip(u, v)] for u, v in zip(a, b)]


def complete_snapshot(n, links):
    """Return all (i,j) -> (s, s', s'') for n separated bodies at one instant.

    Supply exactly the 4n−10 links with 0 <= i < j < n and i < 4. Anchors
    0..3 must be noncoplanar. O(n) solves, O(n²) time and output space.
    Intended for consistent data in well-scaled units, without noise fitting.
    """
    if type(n) is not int or n < 4 or not isinstance(links, Mapping) or len(links) != 4 * n - 10:
        raise ValueError("expected n >= 4 and exactly 4n−10 anchor links")
    result = {}
    for key, row in links.items():
        if (not isinstance(key, tuple) or len(key) != 2 or any(type(i) is not int for i in key)
                or not (0 <= key[0] < 4 and key[0] < key[1] < n)):
            raise ValueError(f"invalid anchor link {key!r}")
        if (not isinstance(row, (list, tuple)) or len(row) != 3
                or any(type(x) not in (int, float) for x in row) or row[0] <= 0):
            raise ValueError(f"expected finite (s > 0, s', s'') for {key}")
        try:
            result[key] = tuple(map(float, row))
        except OverflowError as exc:
            raise ValueError(f"out of floating-point range for {key}") from exc
        if not all(map(isfinite, result[key])):
            raise ValueError(f"nonfinite data for {key}")

    def products(i):
        def entry(j, k):
            edge = 0 if i == j else result[min(i, j), max(i, j)][k]
            return (result[0, i][k] + result[0, j][k] - edge) / 2

        return tuple(tuple(entry(j, k) for j in (1, 2, 3)) for k in range(3))

    G, rate, second = map(tuple, zip(*(products(i) for i in (1, 2, 3))))
    solve = _solve_for(G)
    anchor_scale = [max(abs(result[p][k]) for p in combinations(range(4), 2)) for k in range(3)]
    g, c = {}, {}
    for i in range(4, n):
        g[i] = products(i)
        c[i] = _coordinates(g[i], solve, rate, second)
        # The fourth anchor supplies a check for each derivative order.
        for k, actual in enumerate(_squared(g[i], c[i])):
            scale = max(anchor_scale[k], *(abs(result[j, i][k]) for j in range(4)))
            if not isfinite(actual) or abs(actual - result[0, i][k]) > 1e-9 * scale:
                raise ValueError(f"inconsistent or poorly conditioned data for body {i}, derivative {k}")

    for i, j in combinations(range(4, n), 2):
        triple = _squared(_difference(g[i], g[j]), _difference(c[i], c[j]))
        if triple[0] <= 0 or not all(map(isfinite, triple)):
            raise ValueError(f"coincident bodies or numerical failure at {(i, j)}")
        result[i, j] = triple
    return result


if __name__ == "__main__":
    # Four fixed anchors at the origin and unit axes. Two other bodies
    # start at (1,1,1), (2,1,1) and move along x with speeds 1 and -1.
    links = {
        (0, 1): (1, 0, 0), (0, 2): (1, 0, 0), (0, 3): (1, 0, 0),
        (1, 2): (2, 0, 0), (1, 3): (2, 0, 0), (2, 3): (2, 0, 0),
        (0, 4): (3, 2, 2), (1, 4): (2, 0, 2), (2, 4): (2, 2, 2), (3, 4): (2, 2, 2),
        (0, 5): (6, -4, 2), (1, 5): (3, -2, 2), (2, 5): (5, -4, 2), (3, 5): (5, -4, 2),
    }
    print("From 14 anchor links, missing pair (4, 5) has (s, s', s'') =", complete_snapshot(6, links)[4, 5])
