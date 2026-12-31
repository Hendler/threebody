"""Geometry, source independence and failure cases for the three-frame inverse."""

import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import unittest

import forced_motion as fm
import triangle as tr
import weigh_triangle as wt


class Weighing(unittest.TestCase):
    def test_accuracy_from_direct_newtonian_positions(self):
        model = tr.model_for(tr.presets()["tilt"])
        masses = [b.mass for b in model.bodies]
        center = tuple(b.pos for b in model.bodies)
        v = tuple(b.vel for b in model.bodies)
        acc = fm.accelerations(model, center, v)
        exact = wt.fit([(tr.close(tr.two(center)), tr.close(tr.two(acc)))])
        self.assertLess(math.dist(exact.masses, masses), 2e-13)
        self.assertLess(exact.residual, 1e-13)
        errors = []
        for h in (0.02, 0.01, 0.005):
            frames = [
                (-h, fm.simulate_state(model, h, 16, backward=True)[0]),
                (0, center),
                (h, fm.simulate(model, h, 16)),
            ]
            _, guess = wt.infer(frames)
            errors.append(math.dist(guess.m, masses))
            self.assertLess(max(math.dist(p, q) for p, q in zip(guess.bodies()[1], v)), h * h)
        for a, b in zip(errors, errors[1:]):
            self.assertTrue(3.95 < a / b < 4.05)

    def test_no_hidden_data_in_csv(self):
        stream = io.StringIO()
        print("t,A_x,A_y,A_z,B_x,B_y,B_z,C_x,C_y,C_z,A_mass,C_vz", file=stream)
        for t, points in wt.example():
            print(t, *(c for p in points for c in p), "ignored", "unused", sep=",", file=stream)
        result, count, miss = wt.check(wt.read_csv(io.StringIO(stream.getvalue())))
        self.assertLess(math.dist(result.masses, [1, 1.25, 0.75]), 0.00006)
        self.assertEqual(count, 538)
        self.assertAlmostEqual(miss, 0.0002910577, delta=1e-7)

    @unittest.skipUnless(shutil.which("node"), "Node needed to check the browser calculation")
    def test_camera_and_relative_estimates_without_hidden_inputs(self):
        # Build centered Verlet samples using independent Cartesian accelerations.
        # JS receives no masses, velocities, preset names or frame transforms.
        case = tr.presets()["tilt"]
        m, v = [1.75, 1.5, 0.83], case["v"]

        def frames(x, camera=tr.ZERO):
            model = tr.model_for(dict(x=x, v=v, m=m))
            a = [tr.sub(ai, camera) for ai in fm.accelerations(model, x, v)]
            return [
                dict(t=t, x=tr.shift(tr.shift(x, v, t), a, 0.5 * t * t)) for t in (-0.01, 0, 0.01)
            ]

        tilted = [(x, y, y - 0.5 * x) for x, y, _ in case["x"]]
        sets = [
            frames(tilted),
            frames(tilted, (0.005, 0, 0)),
            frames(tr.presets()["ring"]["x"]),
            frames(tr.presets()["pass"]["x"]),
        ]
        js = """
const {weigh} = require("./web/triangle.js")();
console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0,"utf8")).map(weigh)));
"""
        data = subprocess.run(
            ["node", "-e", js],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            text=True,
            input=json.dumps(sets),
            capture_output=True,
            timeout=10,
        )
        stationary, moving, ring, straight = json.loads(data.stdout)
        for estimate in [stationary["sides"], stationary["paths"], moving["sides"], ring["paths"]]:
            self.assertLess(math.dist(estimate, m), 1e-8)
        self.assertGreater(math.dist(moving["paths"], m), 0.005)
        self.assertIsNone(ring["sides"])
        self.assertAlmostEqual(ring["mass"], sum(m))
        self.assertIsNone(straight["sides"])
        self.assertIsNone(straight["paths"])

    def test_exact_step_rule_and_held_out_forecast(self):
        case = tr.presets()["tilt"]
        state = tr.State.from_model(tr.model_for(case))
        frames = [(t, s.bodies()[0]) for t, s in tr.simulate(state, 1, 70)]
        result, count, miss = wt.check(frames)
        self.assertLess(math.dist(state.m, result.masses), 1e-9)
        self.assertEqual(count, 68)
        self.assertLess(miss, 1e-9)
        frames[-1] = (frames[-1][0], tr.shift(frames[-1][1], [(1, 0, 0)] * 3, 2))
        altered, _, miss = wt.check(frames)
        self.assertEqual(result, altered)
        self.assertAlmostEqual(miss, 2)

    @unittest.skipUnless(shutil.which("node"), "Node needed to check the browser forecast")
    def test_browser_predicts_from_three_and_scores_the_rest(self):
        frames = list(wt.example())
        _, count, peak = wt.check(frames)
        js = """
const m = require("./web/triangle.js")();
const data = JSON.parse(require("fs").readFileSync(0,"utf8"));
const results=[0,.05].map(a=>{
  const points=data.map(([t,x])=>({t,x:x.map(p=>m.sub(p,[a*t*t/2,0,0]))}));
  const predictions=m.predictThree(points.slice(0,3),points.length-3).predictions;
  const later=points.slice(3).map(p=>p.x);
  const errors=m.scoreThree(predictions,later);
  later.at(-1).forEach(p=>{p[0]+=10;});
  return {errors,count:predictions.length,altered:m.scoreThree(predictions,later)};
});
console.log(JSON.stringify(results));
"""
        data = subprocess.run(
            ["node", "-e", js],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            text=True,
            input=json.dumps(frames),
            capture_output=True,
            timeout=10,
        )
        normal, moving = json.loads(data.stdout)
        self.assertEqual(normal["count"], count)
        self.assertAlmostEqual(normal["errors"]["position"], peak, delta=1e-8)
        self.assertAlmostEqual(normal["errors"]["length"], 0.000163145, delta=1e-8)
        self.assertGreater(normal["altered"]["position"], 9.99)
        self.assertAlmostEqual(normal["errors"]["length"], moving["errors"]["length"], delta=1e-8)
        self.assertAlmostEqual(moving["errors"]["position"], 2.017522, delta=0.00001)

    def test_when_a_second_shape_is_necessary(self):
        m = [1, 2, 4]

        def sample(x):
            pos = [(u, 0, 0) for u in x]
            model = tr.model_for(dict(m=m, x=pos, v=[tr.ZERO] * 3))
            acc = fm.accelerations(model, pos, [tr.ZERO] * 3)
            return tr.close(tr.two(pos)), tr.close(tr.two(acc))

        a, b, c = sample((-1, 0, 2)), sample((2, 0, -4)), sample((-1, 0, 3))
        with self.assertRaisesRegex(ValueError, "collinear"):
            wt.fit([a, b])
        self.assertLess(math.dist(wt.fit([a, c]).masses, m), 1e-11)
        ring = tr.State.from_model(tr.model_for(tr.presets()["ring"]))
        circular = (tr.close(ring.edges), tr.close(tr.acceleration(ring.m, ring.edges)))
        with self.assertRaisesRegex(ValueError, "equilateral"):
            wt.fit([circular])

    def test_acceleration_budget_is_sharp_for_every_mass(self):
        # The initial triangle lies in the xy plane. An out-of-plane acceleration
        # cannot be fitted by any masses. It uses part of the error budget.
        case = tr.presets()["tilt"]
        r = tr.two(case["x"])
        e = tr.close(r)
        m = case["m"]
        accelerations = tr.close(tr.acceleration(m, r))
        observed = tr.shift(accelerations, [(0, 0, 3), (0, 0, -3), tr.ZERO], 0.001)
        result = wt.fit([(e, observed)])
        self.assertLess(math.dist(result.masses, m), 1e-13)
        self.assertAlmostEqual(result.residual, 0.003 * math.sqrt(2))
        with self.assertRaisesRegex(ValueError, "no mass triple"):
            result.radii(0.004)
        self.assertEqual(result.radii(result.residual), (0, 0, 0))
        epsilon = 0.005
        f = tr.pulls(e)
        s = tuple(map(sum, zip(*f)))
        ss = tr.dot(s, s)
        beta = [tr.dot(x, s) / ss for x in f]
        p = sum(tr.norm(tr.sub(x, tr.scale(s, b))) ** 2 for x, b in zip(f, beta))
        for i, radius in enumerate(result.radii(epsilon)):
            for sign in (-1, 1):
                # Saturate both square terms in Mass.radiusBound.
                weight = sign * radius / result.gain[i] ** 2
                change = [
                    weight * (b * beta[i] / p + ((j == i) - 1 / 3) / ss) for j, b in enumerate(beta)
                ]
                other = tr.add(m, change)
                self.assertGreater(min(other), 0)
                self.assertAlmostEqual(other[i] - m[i], sign * radius)
                different = tr.close(tr.acceleration(other, r))
                distance = math.sqrt(sum(math.dist(x, y) ** 2 for x, y in zip(different, observed)))
                self.assertAlmostEqual(distance, epsilon)

    def test_invalid_inputs(self):
        for data in ["", "t,A_x\n0,nan", "t,A_x\n0,4"]:
            with self.assertRaises((KeyError, ValueError)):
                wt.check(wt.read_csv(io.StringIO(data)))
        f = list(wt.example())[:3]
        with self.assertRaisesRegex(ValueError, "evenly spaced"):
            wt.infer([f[0], f[1], (1, f[2][1])])


if __name__ == "__main__":
    unittest.main()
