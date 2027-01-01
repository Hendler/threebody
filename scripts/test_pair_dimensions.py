"""Regression checks for the dimensional cutoff in docs/focus.md."""

from fractions import Fraction as F
from itertools import combinations_with_replacement
import json
from math import fsum, sqrt
from pathlib import Path
import re
import unittest

import focus_dimensions as dimensions


class DimensionTests(unittest.TestCase):
    def test_fourth_moment_identity(self):
        # Both sides are symmetric polynomials of degree at most four in
        # each variable. Five distinct inputs per coordinate suffice.
        for a in combinations_with_replacement(range(5), 4):
            mean = F(sum(a), 4)
            second = F(sum(x*x for x in a), 4)
            v, c3, c4 = (sum((x - mean)**j for x in a) / 4 for j in (2, 3, 4))
            # Expand E[(sum a_i^2 U_i^2)^2] directly using sphere moments.
            el2 = sum(F(x*x*y*y, 8 if i == j else 24)
                      for i, x in enumerate(a) for j, y in enumerate(a))
            gap = 3 * ((second + v)**2 - el2)
            self.assertEqual(gap, 2*mean**2*v - 4*mean*c3 + 10*v**2 - c4)
            self.assertEqual(v*gap, 2*(mean*v - c3)**2 + 10*v**3 - v*c4 - 2*c3**2)
            self.assertGreaterEqual(gap, v**2)
            self.assertEqual(gap == 0, len(set(a)) == 1)

    def test_exact_finite_bounds(self):
        five, larger = dimensions.finite_margin_bounds()
        self.assertGreater(five, F(104, 100))
        self.assertGreater(larger, F(103, 100))

    def test_five_dimensional_probability_at_finite_margin(self):
        # Independent numerical integration of the two beta laws. Set nu=1.
        # Substitute x = q s^2 in B_q(5/2, 5/2). Common factors cancel.
        d = 250000
        grid = [(j + .5) / 128 for j in range(128)]

        def probability(r):
            q = r / (r + d)
            return q**2.5 * fsum(s**4 * (1 - q*s*s)**1.5 for s in grid)

        witness = fsum(1.5 * (1 - t*t) * probability(1 + (25 + 264*t*t)*100 / 25.21)
                       for t in grid) / len(grid)
        ratio = witness / probability((sqrt(101) + 10)**2)
        self.assertGreater(ratio, dimensions.finite_margin_bounds()[0])
        self.assertLess(ratio, dimensions.tail_five(.1))

    def test_tail_ratios(self):
        self.assertAlmostEqual(dimensions.tail_five(.1), 1.09277714, places=7)
        self.assertAlmostEqual(dimensions.tail_five(0), 1.10145349, places=7)
        self.assertLess(dimensions.rank_one_limit(5), 1)
        for n, limit in [(6, 1.09542), (7, 1.62444), (8, 2.58908)]:
            self.assertAlmostEqual(dimensions.rank_one_limit(n), limit, places=5)

    def test_manuscript_wave_coefficients(self):
        # The standalone preprint prints the full benchmark in four columns.
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "examples/triangle-wave.json").read_text())
        tex = (root / "docs/steering.tex").read_text()
        rows = tex.split(r"\hline")[-1].split(r"\end{tabular}")[0].strip().splitlines()
        columns = [[], [], [], []]
        for row in rows:
            fields = row.split("&")
            self.assertEqual(len(fields), 16)
            for j, column in enumerate(columns):
                values = re.findall(r"-?\d+", " ".join(fields[4*j:4*j+4]))
                if values:
                    column.append(list(map(int, values)))
        self.assertEqual(columns[0] + columns[1], data["even"]["terms"])
        self.assertEqual(columns[2] + columns[3], data["odd"]["terms"])


if __name__ == "__main__":
    unittest.main()
