"""Cross-check the exact five-frame counterexamples and the six-frame rule."""

from fractions import Fraction
from itertools import combinations, product
import math
import unittest

import camera_clock as camera


class FixedFrames(unittest.TestCase):
    def test_independent_truncated_powers_match_the_integer_recurrence(self):
        for row in camera.witnesses():
            values = row.readings()
            self.assertEqual(values[:3], row.first)
            self.assertTrue(all(type(v) is int for v in values))
            for j in range(8):
                weights = (1, 7, 16, 16, 7, 1)
                integrated = sum(w*x for w, x in zip(weights, row.jerk[2*j:]))
                impulse = camera.SCALE if j in (3, 4) else 0
                self.assertEqual(values[j+3]-3*values[j+2]+3*values[j+1]-values[j],
                                 impulse+integrated)
        self.assertEqual(Fraction(camera.CAP, camera.SCALE*camera.RATE**2), Fraction(1, 10**6))
        self.assertEqual(Fraction(48*900000*camera.RATE, camera.SCALE), 108)

    def test_every_five_but_never_the_decisive_six_can_be_hidden(self):
        data = camera.examples()
        selections = list(combinations(camera.FRAMES, 5))
        self.assertEqual(len(selections), 462)
        for frames in selections:
            self.assertTrue(any(camera.hides(row, frames) for row in data.values()), frames)
        for row in data.values():
            self.assertFalse(camera.hides(row, camera.SIX))
            # Check the result against every noise corner with integers.
            for signs in product((-1, 1), repeat=6):
                score = sum(c*(row[i+5]+s*camera.CAP)
                            for c, i, s in zip(camera.WEIGHTS, camera.SIX, signs))
                self.assertGreater(score, 0)
                self.assertLessEqual(abs(Fraction(score, 12*camera.SCALE)-1), camera.six_bound())

    def test_reintegrate_all_twenty_physical_examples(self):
        for witness, sign, mirror in product(camera.witnesses(), (-1, 1), (False, True)):
            reports = camera.integrate(witness, sign, mirror)
            self.assertEqual(set(reports), set(camera.FRAMES))
            for i, angle in reports.items():
                offset = sign*witness.jet(i/camera.RATE, mirror)[0]
                self.assertAlmostEqual(angle-math.pi/2, offset, delta=3e-13)
            left = witness.state(-1e-11, sign, mirror)[2]
            right = witness.state(1e-11, sign, mirror)[2]
            self.assertLess(max(map(math.dist, left, right)), 1e-7)
            estimate = camera.six_estimate([reports[i] for i in camera.SIX])
            self.assertGreater(estimate*sign, 0)
            self.assertLess(abs(estimate-sign), float(camera.six_bound()))

    def test_six_frame_rule_can_reach_both_error_limits(self):
        # K changes sign at 1.5. The normalized residual has third
        # derivative M on the first segment and -M on the second.
        for direction in (-1, 1):
            readings = []
            for j, c in zip(camera.SIX, camera.WEIGHTS):
                x = abs(j)
                rem = (x**3-2*max(0, x-1.5)**3)/6
                noise = math.copysign(1e-6, c)
                t = j/camera.RATE
                angle = 1.2+2*t-3*t*t+max(0, t)**2
                readings.append(angle+direction*(math.copysign(108*rem/camera.RATE**3, j)+noise))
            error = camera.six_estimate(readings)-1
            self.assertAlmostEqual(error, direction*float(camera.six_bound()), delta=2e-11)
        self.assertEqual(camera.six_bound(), Fraction(26171, 26400))

    def test_four_and_six_in_the_two_simulated_environments(self):
        for sign, air in product((1, -1), (False, True)):
            for hz in (110, 114):
                a, ra, b, rb = camera.comparison(hz, air, sign)
                self.assertLess(abs(a), ra)
                self.assertEqual(abs(b) > rb, hz == 114)
                self.assertLess(rb, 1)
                self.assertLess(abs(b-sign), rb)


if __name__ == "__main__":
    unittest.main()
