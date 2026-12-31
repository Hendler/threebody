"""Held-out JPL positions, refinement, and two independent implementations."""

import json
import math
import shutil
import subprocess
import unittest

import build_demo
import forced_motion as fm
import lunar_check as moon
import triangle as tr


class January(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial, cls.reference = moon.reference()
        cls.prediction = moon.predict(cls.initial)

    def test_initial_state_is_separate_from_reference(self):
        self.assertEqual(set(self.initial), {"m", "x", "v"})
        self.assertEqual(len(self.reference), 30)
        result = moon.errors(self.prediction, self.reference)
        self.assertAlmostEqual(result[29][0], 19815.359, delta=.002)
        self.assertAlmostEqual(result[29][1], .9016, delta=.0002)
        self.assertAlmostEqual(moon.rms(result)[0], 15603.106, delta=.002)
        self.assertAlmostEqual(moon.rms(result)[1], .6762, delta=.0002)
        self.assertTrue(all(0 < three < 1 < two for two, three in result))

    def test_refinement_and_cartesian_rk4(self):
        finer = moon.predict(self.initial, 192)
        self.assertLess(max(math.dist(a,b) for x,y in zip(finer,self.prediction,strict=True)
                            for a,b in zip(x,y,strict=True)), .0002)
        model = tr.model_for(self.initial)
        for skip in (0, 1):
            with self.subTest(omit_sun=bool(skip)):
                positions = fm.simulate(fm.Model(model.bodies[skip:]), 30*moon.DAY, 2880)
                estimate = tr.sub(positions[-1],positions[-2])
                self.assertLess(math.dist(estimate,self.prediction[-1][1-skip]), .0002)

    @unittest.skipUnless(shutil.which("node"), "Node needed for the browser solver")
    def test_both_forecasts_in_the_browser_for_all_days(self):
        program = """
const physics = require("./web/triangle.js")();
const frames=physics.january(JSON.parse(require("fs").readFileSync(0,"utf-8")));
const rows=frames.filter((f,i)=>i>0 && i%96===0).map(f=>[f.two,f.three]);
console.log(JSON.stringify(rows));
"""
        row = subprocess.run(["node", "-e", program], check=True, capture_output=True,
                             cwd=build_demo.ROOT,input=json.dumps(self.initial),text=True,timeout=20)
        for pair, expected in zip(json.loads(row.stdout),self.prediction,strict=True):
            for a,b in zip(pair,expected,strict=True):
                self.assertLess(math.dist(a,b), .00001)


if __name__ == "__main__":
    unittest.main()
