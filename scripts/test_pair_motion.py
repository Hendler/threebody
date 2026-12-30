"""Regression checks for the claims and runnable examples in the research note."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pair_motion as pm
from test_pair_cartesian import MASSES, TRIANGLE, cartesian_derivatives, taylor


class PairMotion(unittest.TestCase):
    def test_derivatives_and_figure(self):
        """Independent Cartesian Taylor integration and differentiation of both motions."""
        self.assertEqual(pm.observation(MASSES, pm.DEMO_SNAPSHOT), pm.Observation(2, 5, 0, -12))
        for sign, state in zip((1, -1), pm.demo_states(), strict=True):
            pos = TRIANGLE
            vel = tuple((-sign * y, sign * x, int(i == 2)) for i, (x, y, _) in enumerate(pos))
            spin = sign * math.sqrt(3)
            self.assertAlmostEqual(state[9], -spin)
            expected = [
                (1, 1, 1),
                (0, 0, 0),
                (-6, -4, -4),
                (0, 0, 0),
                (30, 13, 10),
                (0, -6 * spin, 12 * spin),
            ]
            for row, ref in zip(cartesian_derivatives(MASSES, pos, vel)[1], expected, strict=True):
                for value, exact in zip(row, ref, strict=True):
                    self.assertAlmostEqual(value, exact, places=11)

            fine = state
            for n in range(701):
                coords, s = cartesian_derivatives(MASSES, pos, vel)
                for x, y, z in zip(state[:3], fine[:3], s[0], strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-8)
                    self.assertAlmostEqual(x, z, delta=1e-8)
                if n < 700:
                    pos = taylor(coords, 0.001)
                    vel = taylor(coords[1:], 0.001)
                    state = pm.step(MASSES, state, 0.001)
                    fine = pm.step(MASSES, pm.step(MASSES, fine, 0.0005), 0.0005)
            self.assertAlmostEqual(state[2], 0.268042557 if sign == 1 else 0.133942214, places=8)

    def test_bounded_error_delay(self):
        for substeps in (1, 2):
            a, b = pm.demo_states()
            dt = 0.001 / substeps
            for sample in range(1, 111):
                for _ in range(substeps):
                    a, b = pm.step(MASSES, a, dt), pm.step(MASSES, b, dt)
                if max(abs(x - y) for x, y in zip(a[:3], b[:3])) > 4e-6:
                    break
            self.assertEqual(sample, 103)

    def test_two_candidates_can_have_the_same_sign(self):
        pos = ((0, 0, 0), (1, 0, 0), (0, 1, 0))
        r = math.sqrt(0.5)
        for u, v in (((1, 0.75, 0), (-0.75, 0, 0)), ((1, 0.25, r), (-0.25, 0, -r))):
            state = pm.from_cartesian(MASSES, pos, ((0, 0, 0), u, v))
            lo, hi = pm.candidates(MASSES, state[:9])
            self.assertAlmostEqual(lo, -1.5)
            self.assertAlmostEqual(hi, -0.5)

    def test_symmetric_motion(self):
        snapshot = (1, 1, 1, 0, 0, 0, 0, 0, 0)
        self.assertIsNone(pm.observation(MASSES, snapshot))
        for b in (-math.sqrt(12), math.sqrt(12)):
            state = (*snapshot, b)
            self.assertEqual(pm.step(MASSES, state, 0.1), state)

    def test_degenerate_data(self):
        # The distance ODE can pass through collinearity. The numerical
        # endpoint finder needs a nonsingular position matrix.
        state = pm.from_cartesian(MASSES, ((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((0, 0, 0),) * 3)
        self.assertLess(pm.step(MASSES, state, 0.01)[0], 1)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            pm.candidates(MASSES, state[:9])
        with self.assertRaisesRegex(ValueError, "no resolved pair"):
            pm.candidates(MASSES, (1, 1, 1, 0, 0, 0, -8, -8, -8))
        with self.assertRaises(ValueError):
            pm.from_cartesian(MASSES, ((1, 0, 0),) * 3, TRIANGLE)
        with self.assertRaises(ValueError):
            pm.observation((1, 1, 0), pm.DEMO_SNAPSHOT)
        with self.assertRaises(ValueError):
            pm.step(MASSES, state, math.nan)

    def test_cli(self):
        def run(*args):
            return subprocess.run(
                [sys.executable, "-B", pm.__file__, *args], capture_output=True, text=True, timeout=10
            )

        demo = run()
        self.assertEqual(demo.returncode, 0, demo.stderr)
        self.assertTrue(demo.stdout.splitlines()[-1].startswith("0.7,0.26804255"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            bodies = [dict(mass=1, charge=0, pos=r, vel=[0, 0, 0]) for r in TRIANGLE]
            path.write_text(json.dumps(dict(bodies=bodies, barycentric=True)))
            result = run("--ic", str(path), "--steps", "3", "--stride", "2")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines()[1], "0,1,1,1")
            self.assertEqual(len(result.stdout.splitlines()), 4)
            bodies[0]["charge"] = 1
            path.write_text(json.dumps(dict(bodies=bodies)))
            invalid = run("--ic", str(path))
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("uncharged", invalid.stderr)
            self.assertNotIn("Traceback", invalid.stderr)
