"""Check sparse reconstruction against direct differentiation of every link."""

import unittest
from itertools import combinations

from range_snapshot import complete_snapshot


def measurements(positions):
    def dot(x, y):
        return sum(a * b for a, b in zip(x, y))

    velocities = [(i * i, 2 - i, (-1)**i) for i in range(len(positions))]
    accelerations = [(1 - i, i % 3, 2 * i + 1) for i in range(len(positions))]
    rows = {}
    for i, j in combinations(range(len(positions)), 2):
        r, v, a = ([x - y for x, y in zip(data[i], data[j])]
                   for data in (positions, velocities, accelerations))
        rows[i, j] = dot(r, r), 2 * dot(r, v), 2 * (dot(v, v) + dot(r, a))
    return rows


POINTS = [(1, 2, 3), (2, 2, 4), (1, 4, 5), (4, 5, 3), (1, 0, 8), (9, 7, 1), (2, 4, 1)]
ALL = measurements(POINTS)
LINKS = {pair: row for pair, row in ALL.items() if pair[0] < 4}


class RangeSnapshot(unittest.TestCase):
    def test_moving_tetrahedron(self):
        self.assertEqual(len(LINKS), 18)
        actual = complete_snapshot(7, LINKS)
        self.assertEqual(actual.keys(), ALL.keys())
        for pair, row in ALL.items():
            for got, want in zip(actual[pair], row):
                self.assertAlmostEqual(got, want, places=8)

    def test_geometry(self):
        for height in (0, 1e-6):
            with self.assertRaisesRegex(ValueError, "anchor"):
                complete_snapshot(4, measurements([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, height)]))

    def test_inconsistent_fourth_range(self):
        for k in range(3):
            changed = list(LINKS[3, 6])
            changed[k] += 1
            with self.assertRaisesRegex(ValueError, f"body 6, derivative {k}"):
                complete_snapshot(7, {**LINKS, (3, 6): changed})

    def test_invalid_data(self):
        bad = dict(LINKS)
        bad[4, 5] = bad.pop((0, 4))
        bad_rows = ((0, 1, 2), (1, float("nan"), 3), (3, 4), (10**400, 0, 0))
        for links in [bad, {}] + [{**LINKS, (1, 4): row} for row in bad_rows]:
            with self.assertRaises(ValueError):
                complete_snapshot(7, links)
