"""Keep the standalone browser simulation consistent with the Python model."""

from html.parser import HTMLParser
import json
from itertools import product
import math
import shutil
import subprocess
import unittest

import build_demo
import perfect_spin
import spin_probe as probe


class OfflineDemo(unittest.TestCase):
    def test_published_page_is_current_and_needs_no_server(self):
        html = build_demo.render()
        self.assertEqual(build_demo.FILE.read_bytes(), html.encode("utf-8"),
                         "Run just demo after changing the simulation")
        self.assertNotIn("/*__", html)
        self.assertNotIn("<script src=", html)
        self.assertNotIn("<link rel=", html)
        self.assertNotIn("fetch(", html)

        # An experiment must never silently bind to another one's control.
        ids, references = [], set()

        class Page(HTMLParser):
            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                if "id" in values:
                    ids.append(values["id"])
                for key in ("aria-labelledby", "aria-describedby", "for"):
                    references.update(values.get(key, "").split())
                if tag == "a" and values.get("href", "").startswith("#"):
                    references.add(values["href"][1:])

        page = Page()
        page.feed(html)
        page.close()
        self.assertCountEqual(ids, set(ids))
        self.assertFalse(references.difference(ids), references.difference(ids))

    @unittest.skipUnless(shutil.which("node"), "Node needed for comparison of the two integrators")
    def test_browser_and_reference_implementations_agree(self):
        # JS integrates in two dimensions and uses atan2. Python integrates in
        # three dimensions and recovers the angle from the three side lengths.
        cases = list(product((.05, 1, 1.5), (0, .004, .02), (1, -1), (False, True), ("box",)))
        cases += list(product((.05, 1, 1.5), (.003*math.sqrt(2), .02), (1, -1), (False, True), ("tent",)))
        configs = [(1e-7, 0), (1e-6, 60), (1e-4, 240), (1e-6, 0)]
        program = """
const p = require('./web/physics.js');
const {params, cases, configs} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const physics = p(params);
const outcomes = cases.map(([k,d,s,air,profile]) => {
  const path = physics.path(s,k,air,-1.25,1.25,d,profile);
  const frame = Array.from(path.at(1.25)).slice(0,6);
  const tests = configs.map(([eps,rate]) => {
    const plan = physics.schedule(k,eps,rate,d,profile);
    return {plan, ...physics.measure(plan,s,air)};
  });
  return {frame, tests};
});
const orbits = [-1,1].map(sign => {
  const orbit = physics.controlled(sign,-.75,.75);
  return [-.75,-.01,0,.01,.75].map(t=>orbit.at(t));
});
console.log(JSON.stringify({outcomes,orbits}));
"""
        inp = dict(params=build_demo.configuration(), cases=cases, configs=configs)
        result = subprocess.run(["node", "-e", program], text=True, input=json.dumps(inp),
                                cwd=build_demo.ROOT, capture_output=True, timeout=20, check=True)
        data = json.loads(result.stdout)
        self.assertEqual(len(data["outcomes"]), len(cases))
        for case, output in zip(cases, data["outcomes"]):
            k, d, spin, air, profile = case
            with self.subTest(case=case):
                frame = probe.positions(1.25, spin, k, air, 420, d, profile)
                self.assertLess(math.dist(output["frame"], planar(frame)), 1e-7)
                for (eps, rate), test in zip(configs, output["tests"]):
                    m = probe.FINITE_JERK if d else probe.JERK
                    if rate:
                        plan = probe.fixed_rate(k, eps, m, rate, d, profile=profile)
                    else:
                        plan = probe.schedule(k, eps, m, d, profile)
                    self.assertLess(math.dist(plan.times, test["plan"]["times"]), 1e-13)
                    self.assertAlmostEqual(plan.error, test["plan"]["error"], delta=1e-10)
                    values = probe.readings(plan, spin, air)
                    self.assertLess(math.dist(values, test["readings"]), 5e-14)
                    self.assertAlmostEqual(plan.estimate(values), test["value"], delta=3e-8)
                    self.assertEqual(abs(plan.estimate(values)) > plan.error, test["decided"])
        for spin, row in zip([-1, 1], data["orbits"]):
            for t, sample in zip([-.75, -.01, 0, .01, .75], row):
                self.assertLess(math.dist(planar(perfect_spin.exact(t, spin)[0]), sample), 1e-13)


def planar(positions):
    return [value for x, _, z in positions for value in (x, z)]


if __name__ == "__main__":
    unittest.main()
