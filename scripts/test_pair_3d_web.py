"""The published JavaScript receives the same arbitrary 3D inputs as the reference."""

import json
import math
import shutil
import subprocess
import unittest

import build_demo
import triangle as tr


@unittest.skipUnless(shutil.which("node"), "Node needed for the browser solver")
class OrbitJS(unittest.TestCase):
    def test_orbit_states_crossings_and_observables(self):
        cases = tr.presets()
        # Independent xyz coordinates, a center offset and a boost.
        cases["custom"] = dict(x=[[0, 1, 2], [1, 2, 1], [-1, 3, 2]], m=[1, 4, 2],
                               v=[[1, 2, -1], [1, 4, 0], [-.9, 3, 1]], duration=.3)
        cases["close"] = dict(x=[[0, 0, 0], [1, 0, 0], [0, 0, 3]], m=[1, 1, 1],
                              v=[[0]*3]*3, duration=3)
        code = """
const model = require("./web/triangle.js")();
const cases = JSON.parse(require("fs").readFileSync(0,"utf-8"));
const out = {};
for (const [key,input] of Object.entries(cases)) {
  const r = model.solve(input);
  const states = r.frames.flatMap((f,i) => i%30 && i!==r.frames.length-1 ? [] :
    [{...model.absolute(r,f),i,plane:f.plane,angle:f.angle}]);
  out[key] = {states, dt:r.dt, J:r.J, warning:r.warning};
}
console.log(JSON.stringify(out));
"""
        res = subprocess.run(["node", "-e", code], cwd=build_demo.ROOT, check=True, timeout=20,
                             input=json.dumps(cases), text=True, capture_output=True)
        out = json.loads(res.stdout)
        self.assertIn("close encounter", out["close"]["warning"])
        self.assertGreater(len(out["close"]["states"]), 1)
        for name in ("tilt", "pass", "eight", "ring", "custom"):
            with self.subTest(case=name):
                row = out[name]
                self.assertFalse(row["warning"])
                s = tr.State.from_model(tr.model_for(cases[name]))
                self.assertLess(math.dist(row["J"], s.momentum()), 2e-14)
                step = 0
                for data in row["states"]:
                    while step < data["i"]*8:
                        s = s.step(row["dt"])
                        step += 1
                    for expected, actual in zip(s.bodies(), (data["x"], data["v"])):
                        for u, v in zip(expected, actual):
                            self.assertLess(math.dist(u, v), 1e-10)
                    feature = s.plane()
                    if feature is None:
                        self.assertIsNone(data["plane"]["rate"])
                        self.assertIsNone(data["angle"])
                    else:
                        for attr in ("rate", "floor"):
                            self.assertAlmostEqual(getattr(feature, attr), data["plane"][attr], delta=1e-9)
                        self.assertEqual(feature.lineup, data["plane"]["lineup"])
                        self.assertAlmostEqual(abs(tr.dot(feature.line, data["plane"]["line"])), 1)
                        self.assertIsNotNone(data["angle"])


if __name__ == "__main__":
    unittest.main()
