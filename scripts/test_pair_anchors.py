"""Observe moving 3D reference points under gravity, shear, drag and lift."""

from dataclasses import replace
import math
import unittest

import anchor_probe as ap
import forced_motion as fm


class ActiveAnchors(unittest.TestCase):
    def test_recovery_from_links_and_curvature_jumps_only(self):
        for n in (4, 6, 100):
            model = ap.demo_model(n)
            for kicks in ((1, .4, 0), (-.75, 0, 1.5), (1, -2, .5)):
                links, jumps = ap.observe(model, kicks)
                self.assertEqual(len(links), 4*n-10)
                self.assertEqual(len(jumps), 6)
                rows = ap.reconstruct(n, links, jumps, kicks)
                self.assertEqual(len(rows), n)
                self.assertLess(max(ap.errors(model, rows)), 2e-12)

    def test_one_kick_can_leave_opposite_spins_indistinguishable(self):
        # Rigid spin around AB. A single radial push on B cannot see it.
        base = ap.demo_model(6)
        def spin(sign):
            bodies = tuple(replace(body, vel=(0, -sign*(body.pos[2]-1), sign*(body.pos[1]-2)))
                           for body in base.bodies)
            return replace(base, bodies=bodies)

        single = (1, 0, 0)
        left, right = (ap.observe(spin(sign), single) for sign in (1, -1))
        self.assertEqual(left[0], right[0])
        for key in left[1]:
            self.assertAlmostEqual(left[1][key], right[1][key], places=12)
        with self.assertRaisesRegex(ValueError, "distinct"):
            ap.reconstruct(6, *left, single)
        double = [ap.observe(spin(sign)) for sign in (1, -1)]
        self.assertGreater(max(abs(x-y) for x, y in zip(double[0][1].values(), double[1][1].values())), .1)

    def test_rejects_missing_measurements_and_degenerate_geometry(self):
        model = ap.demo_model(6)
        links, jumps = ap.observe(model)
        for broken in ({}, dict(jumps, extra=1), {**jumps, (0, 3): math.inf}):
            with self.assertRaises(ValueError):
                ap.reconstruct(6, links, broken)
        with self.assertRaises(ValueError):
            ap.reconstruct(6, {**links, (0, 4): (4, 0)}, jumps)
        bodies = list(model.bodies)
        bodies[3] = replace(bodies[3], pos=(.5, 2.5, 1))
        with self.assertRaises(ValueError):
            ap.reconstruct(6, *ap.observe(fm.Model(tuple(bodies))))


if __name__ == "__main__":
    unittest.main()
