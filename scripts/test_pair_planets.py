"""Checks for the two-source experiment and the Newtonian omission bound."""

from collections import Counter
import csv
from fractions import Fraction
import json
import math
import shutil
import statistics
import subprocess
import unittest

import grasse_source
import lunar_check
import omission
import planet_check as pc


class Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.rows = pc.load()
        cls.stored = json.loads(pc.SUMMARY.read_text())
        with pc.PAIRS.open(newline="") as stream:
            cls.csv = list(csv.DictReader(stream))

    def test_two_stations_have_their_own_times_and_geometry(self):
        self.assertEqual(Counter(r.site for r in self.rows), {"Grasse": 963, "Apache Point": 131})
        self.assertEqual(len({r.obs.utc for r in self.rows}), 1094)
        self.assertEqual(len(self.raw["inpop_moon"]), 1094)
        ap = [r for r in self.rows if r.site == "Apache Point"]
        self.assertEqual(len({r.obs.utc[:10] for r in ap}), 23)
        first = "5 20240103130120000000026411358623458370610 35   489457  72538 -2854 5320 0250  GSFC-CRD"
        self.assertEqual(list(grasse_source.records([first])), [])
        self.assertEqual(list(grasse_source.records([first], 70610)), [ap[0].obs])
        self.assertEqual(ap[0].obs.utc, "2024-01-03T13:01:20.0000000")
        self.assertEqual(ap[-1].obs.utc, "2024-08-11T03:52:40.0000000")
        for row, saved in zip(self.rows, self.csv, strict=True):
            self.assertEqual((row.site, row.obs.utc, row.obs.ticks),
                             (saved["station"], saved["launch_utc"], int(saved["round_trip_0.1ps"])))
            self.assertAlmostEqual(math.hypot(*row.geometry.ground[:3]), 6375, delta=15)
        self.assertEqual(len(self.raw["de440"]), 12)
        self.assertNotEqual(self.raw["de440"]["2024-01"], self.raw["inpop21a"]["2024-01"])

    def test_all_archived_scores_and_range_swap(self):
        for source in pc.SOURCES:
            states = [r.geometry.moon if source == "de440" else r.french for r in self.rows]
            reference = pc.ranges(self.rows, states)
            self.assertLess(max(abs(r-float(z[source+"_m"])) for r,z in zip(reference, self.csv)), .000001)
            for rule in ("monthly", "annual"):
                for site in pc.STATIONS:
                    selected = [(r.obs.metres, float(z[source+"_m"]), float(z[source+"_"+rule+"_m"]))
                                for r,z in zip(self.rows, self.csv) if r.site == site]
                    entry = self.stored["stations"][source][rule][site]
                    self.assertEqual(entry["count"], len(selected))
                    for i, label in [(1, "reference"), (2, "reduced")]:
                        errors = sorted(abs(row[i]-row[0]) for row in selected)
                        stats = entry["misses"][label]
                        self.assertAlmostEqual(stats["median"], statistics.median(errors), delta=.000001)
                        self.assertAlmostEqual(stats["p95"], errors[math.ceil(.95*len(errors))-1], delta=.000001)
                        self.assertAlmostEqual(stats["rms"], math.sqrt(statistics.fmean(x*x for x in errors)),
                                               delta=.000001)
                    gap = max(abs(a-b) for _,a,b in selected)
                    self.assertAlmostEqual(gap, entry["rangeGap"]["maximum"], delta=.000002)
                    if rule == "monthly":
                        self.assertLess(gap, .027)
                        self.assertLess(entry["positionGap"]["maximum"], .1)
                        self.assertLess(entry["shortcutGap"]["maximum"], .001)
                    else:
                        self.assertGreater(gap, .1)

    def test_a_priori_newtonian_bound(self):
        checked = omission.check()
        self.assertEqual(len(checked), 24)
        cap = omission.micrometres(omission.L_CAP, omission.B_CAP, omission.E_CAP)
        self.assertLess(max(checked.values()), cap)
        self.assertLess(cap, 4)
        self.assertTrue(all(isinstance(x, Fraction) for x in checked.values()))
        with self.assertRaisesRegex(ValueError, "overlap"):
            omission.constants([[0]*6]*10)
        with self.assertRaisesRegex(ValueError, "too long"):
            omission.micrometres(1, 1, 1, 4)
        zero = [Fraction(0)]*6
        # Closest approach lies inside the interval, away from either endpoint.
        self.assertEqual(omission.distance_floor(zero, list(map(Fraction, [8,3,0,-1,0,0])), 20), 3)
        self.assertEqual(omission.distance_floor(zero, list(map(Fraction, [8,3,0,-1,0,0])), 1), 7)
        self.assertEqual(omission.distance_floor(zero, list(map(Fraction, [4,3,0,0,0,0])), 10), 5)


@unittest.skipUnless(shutil.which("node"), "Node needed for numerical propagation")
class Orbits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.rows = pc.load()
        cls.stored = json.loads(pc.SUMMARY.read_text())

    def test_full_january_sweep_and_independent_integrator(self):
        actual = pc.january(self.raw)
        pc.check_summary(actual, self.stored["january"])
        initial, reference = lunar_check.reference()
        # Halve the step for the separate fourth-order Verlet composition.
        # At 192 steps/day its truncation error reaches several millimetres.
        independent = lunar_check.predict(initial, 384)
        for pair, r, offset in zip(independent, reference, actual["three"][1:], strict=True):
            self.assertLess(math.dist([(x-y)*1000 for x,y in zip(pair[1],r)], offset), .0005)
        self.assertAlmostEqual(math.hypot(*actual["reduced"][-1]), .06258, delta=.0001)
        # Adding planets alone can increase the miss at a particular epoch.
        self.assertGreater(math.hypot(*actual["planets"][-1]), math.hypot(*actual["three"][-1]))

    def test_monthly_replay_at_all_1094_epochs(self):
        clock = [(r.obs.utc[:7], r.geometry.elapsed) for r in self.rows]
        with pc.PAIRS.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for source in pc.SOURCES:
            states = pc.predict(self.raw[source], pc.GM[source], clock, "reduced")
            pred = pc.ranges(self.rows, states)
            self.assertLess(max(abs(x-float(r[source+"_monthly_m"]))
                                for x, r in zip(pred, rows, strict=True)), .0001)

    def test_annual_mode_uses_one_start_and_sampling_never_resets_the_grid(self):
        gm = pc.GM["de440"]
        starts = {"2024-01": self.raw["de440"]["2024-01"]}
        clock = [("2024-01", 1132.021), ("2024-02", 12.542)]
        y = pc.predict(starts, gm, clock, "reduced", True)
        self.assertEqual(y[1:], pc.predict(starts, gm, clock[1:], "reduced", True))
        with self.assertRaises(KeyError):
            pc.predict(starts, gm, clock, "reduced", False)

    def test_rotations_and_off_grid_input_contract(self):
        # Independent SPICE pxform of pck00011.tpc at 2024 Jan 1, 00 TDB.
        js = """
const m=require("./scripts/solar_system.js")();
const d=8765.5;
console.log(JSON.stringify([m.earthAxes(d).z,m.moonAxes(d)]));
"""
        pole, moon = json.loads(subprocess.check_output(["node", "-e", js], cwd=pc.SOLVER.parent.parent))
        self.assertLess(math.dist(pole,[.002333012539002,-.0000062638302971,.999997278502925]),1e-12)
        self.assertLess(math.dist(moon["x"],[.911206798727916,-.385280595475907,-.145811634315487]),1e-11)
        for a in "xyz":
            for b in "xyz":
                self.assertAlmostEqual(sum(x*y for x,y in zip(moon[a],moon[b])), int(a==b), delta=1e-12)
        job = pc.january_jobs(self.raw, ["full"], 192)[0]
        for key, bad in (("steps", 0), ("epochs", [20, 10]), ("mu", [-1]*10)):
            out = subprocess.run(["node",str(pc.SOLVER)], input=json.dumps([{**job, key:bad}]),
                                 text=True,capture_output=True,timeout=8)
            self.assertNotEqual(out.returncode, 0)

    def test_missing_pair_first_appears_in_fourth_derivative(self):
        # Five unit masses on a line, initially at rest. Only the 3-to-5
        # interaction is removed. See docs/omission.md for the coefficient.
        states = [[x,0,0,0,0,0] for x in (0,1,-5,3,5)]
        jobs = [dict(states=states, mu=[1]*5, epochs=[1/64,1/32], j2000=0, options={"reduced": r})
                for r in (False,True)]
        full, reduced = pc.run(jobs)
        coefficient = -17353 / 10368000
        for a, b, t in zip(full, reduced, jobs[0]["epochs"]):
            self.assertAlmostEqual((a[0]-b[0])/t**4, coefficient, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
