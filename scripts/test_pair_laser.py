"""Measurement selection, paired scoring and agreement with all archived ranges."""

from collections import Counter
import math
import unittest

import grasse_source as source
import laser_check as laser
import lunar_check as lunar


class LaserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points, cls.distances = laser.read_results()
        cls.starts, cls.geometry = laser.read_geometry()

    def test_source_columns_and_units(self):
        # A single POLAC MINI record, clock digits and time-of-flight kept separate.
        first = "5 202412182128251829792255870024208083 1910112  2251 18  87845  646110642 0635  ARCH-MINI"
        (point,) = source.records(
            [first, first.replace("2024", "2023"), first.replace("1910", "7941")]
        )
        self.assertEqual(point, self.points[-35])
        self.assertEqual(point.utc, "2024-12-18T21:28:25.1829792")
        self.assertEqual(laser.TARGETS[point.target], "Apollo 15")
        self.assertEqual(point.ticks, 25587002420808)
        self.assertAlmostEqual(point.pressure, 878.45)
        self.assertAlmostEqual(point.metres, 383539517.429299, delta=0.00001)
        self.assertEqual(len(self.points), 963)
        self.assertEqual(len(set(p.utc for p in self.points)), 963)
        self.assertEqual(len(set(p.utc[:10] for p in self.points)), 67)
        self.assertEqual(self.points, sorted(self.points))
        self.assertEqual(
            Counter(p.target for p in self.points), {0: 150, 1: 166, 2: 143, 3: 374, 4: 130}
        )
        self.assertEqual(len(self.starts), 11)

    def test_every_predicted_range_and_report(self):
        model = list(laser.predictions(self.points, self.starts, self.geometry))
        differences = [
            abs(a - b)
            for x, y in zip(model, self.distances, strict=True)
            for a, b in zip(x, y, strict=True)
        ]
        self.assertLess(max(differences), 0.005)
        residuals = laser.residuals(self.points, model)
        self.assertEqual(sum(abs(j) < abs(t) for _, t, j in residuals), 952)
        self.assertTrue(all(abs(t) < abs(b) for b, t, _ in residuals))
        for actual, expected in zip(laser.median_miss(residuals), (2722040.473, 70.847, 0.443)):
            self.assertAlmostEqual(actual, expected, delta=0.005)
        for date in {p.utc[:10] for p in self.points}:
            day = [e for e, p in zip(residuals, self.points) if p.utc.startswith(date)]
            _, three, jpl = laser.median_miss(day)
            self.assertLess(jpl, three)

    def test_guaranteed_wins_from_archived_millimetres(self):
        for annual, expectations in (
            (False, {0: 952, 10: 539, 35: 482, 36: 481}),
            (True, {0: 960, 10: 824, 111: 482, 112: 480}),
        ):
            points, estimates = laser.read_results(one_start=annual)
            for allowance, expected in expectations.items():
                self.assertEqual(laser.guaranteed_wins(points, estimates, allowance), expected)
        # Both forecasts lie on the same side of the reading. The exact
        # gap of 20 m allows a tie. A single extra millimetre prevents it.
        for extra, expected in [(0, 0), (0.001, 1)]:
            self.assertEqual(laser.guaranteed_wins(
                [points[0]], [(None, 400000020 + extra, 400000000)], 10), expected)
        with self.assertRaises(ValueError):
            laser.guaranteed_wins(points, estimates, -1)

    def test_observations_only_score_the_forecasts(self):
        # Use an early record so this sensitivity check integrates only a few hours.
        i = 320
        p, g = self.points[i], self.geometry[i]

        def predict(obs, geo):
            return next(laser.predictions([obs], self.starts, [geo]))

        baseline = predict(p, g)
        shifted = p._replace(ticks=p.ticks + 1000000)
        self.assertEqual(baseline, predict(shifted, g))
        self.assertAlmostEqual(shifted.metres - p.metres, 14.9896229, delta=1e-6)
        # The later DE440 Moon state must only affect the DE440 prediction.
        altered = g._replace(moon=[x * 1.001 for x in g.moon])
        other = predict(p, altered)
        self.assertEqual(baseline[:2], other[:2])
        self.assertGreater(abs(baseline[2] - other[2]), 300000)
        with self.assertRaisesRegex(ValueError, "time stamps"):
            predict(p, g._replace(utc=self.points[10].utc))

    def test_one_start_does_not_use_any_later_initial_state(self):
        points, saved = laser.read_results(one_start=True)
        january = {"2024-01": self.starts["2024-01"]}
        actual = list(laser.predictions(points, january, self.geometry, one_start=True))
        for current, reference in zip(actual, saved, strict=True):
            for a, b in zip(current, reference, strict=True):
                if b is None:
                    self.assertIsNone(a)
                else:
                    self.assertAlmostEqual(a, b, delta=0.005)
        for i, p in enumerate(points):
            if p.utc.startswith("2024-01"):
                self.assertEqual(saved[i], self.distances[i])
        errors = laser.residuals(points, actual)
        self.assertEqual(sum(two is None for two, _, _ in errors), 25)
        self.assertEqual(sum(abs(jpl) < abs(three) for _, three, jpl in errors), 960)
        two, three, jpl = laser.median_miss(errors)
        self.assertIsNone(two)
        self.assertAlmostEqual(three, 224.003, delta=0.005)
        self.assertAlmostEqual(jpl, 0.443, delta=0.005)

    def test_irregular_sampling_does_not_reset_the_orbit(self):
        initial, _ = lunar.reference()
        times = [1, 35731.157, 40099.225, 86400 * 1.5]
        states = list(lunar.sample(initial, times))
        self.assertEqual(states[-1], next(lunar.sample(initial, [times[-1]])))
        with self.assertRaisesRegex(ValueError, "ordered"):
            list(lunar.sample(initial, [5, 4]))
        with self.assertRaises(ValueError):
            list(lunar.sample(initial, [float("nan")]))
        for r, v in states[0]:
            self.assertTrue(math.isfinite(math.hypot(*r)))
            self.assertLess(math.hypot(*v), 1.5)


if __name__ == "__main__":
    unittest.main()
