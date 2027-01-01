"""Check every selectable flight, including the comparison that reverses the result."""
import json
import math
import shutil
import subprocess
import unittest
from unittest.mock import patch

import build_demo
import curve_lab as lab
import fitted_orbit as fit
import triangle as tr


class OrbitLab(unittest.TestCase):
    def test_metres_and_refinement(self):
        first, oval = lab.verify()
        self.assertAlmostEqual(first["fitted"],.001049,delta=2e-7)
        self.assertAlmostEqual(first["sixth"],.381336,delta=1e-5)
        self.assertLess(first["kepler"],1e-6)
        self.assertGreater(oval["fitted"],2*oval["sixth"])

    @unittest.skipUnless(shutil.which("node"),"Node needed to compare browser trajectories")
    def test_browser_full_3d_state(self):
        examples = lab.configuration()
        experiments = examples["moon"] + examples["triangle"]
        code = """
const run=require("./web/curve.js");
const cases=JSON.parse(require("fs").readFileSync(0,"utf8"));
console.log(JSON.stringify(cases.map(c=>[32,64,128,256].map(n=>run(c,n).at(-1)))));
"""
        res = subprocess.run(["node","-e",code],cwd=build_demo.ROOT,
                             input=json.dumps(experiments),capture_output=True,text=True,
                             check=True,timeout=15)
        states = json.loads(res.stdout)
        for e,cases in zip(lab.ECCENTRICITIES,states[:4],strict=True):
            case = fit.satellite(eccentricity=e)
            start = tr.State.from_model(tr.model_for(case))
            for n,js in zip(lab.GRIDS,cases,strict=True):
                state = fit.integrate(start,case["duration"],n)
                for predicted,wanted in zip(js["x"]+js["v"],state.edges+state.rates,strict=True):
                    self.assertLess(math.dist(predicted,wanted),2e-12)
                miss = lab.METRES*math.dist(js["x"][0],lab.experiment(e)["ref"])
                self.assertAlmostEqual(miss,lab.results(e,n)["fitted"],delta=3e-7)

        for d,cases in zip(lab.NUDGES,states[4:],strict=True):
            for n,state in zip(lab.GRIDS,cases,strict=True):
                miss = lab.worst(tr.close(state["x"]),lab.formation(d)["ref"])
                self.assertAlmostEqual(miss,lab.triangle_results(d,n)["fitted"],delta=1e-6)

    def test_portable_fixture_requires_numerical_agreement(self):
        saved = json.loads(lab.BASELINES.read_text(encoding="utf-8"))
        row = saved["triangle"][0]["32"]
        row["kepler"] = math.nextafter(row["kepler"], math.inf)
        with patch.object(lab, "BASELINES") as baseline:
            baseline.read_text.return_value = json.dumps(saved)
            actual = lab.published_configuration()
            self.assertEqual(actual["triangle"][0]["baseline"]["32"], row)
            row["sixth"] += .1
            baseline.read_text.return_value = json.dumps(saved)
            with self.assertRaisesRegex(ArithmeticError, "sixth"):
                lab.published_configuration()

    def test_quadratic_response(self):
        for steps in (32,64,128):
            base = lab.triangle_results(.001,steps)
            twice = lab.triangle_results(.002,steps)
            self.assertTrue(3.9 < twice["fitted"]/base["fitted"] < 4.1)
            self.assertLess(base["fitted"],min(base[m] for m in ("hermite","sixth","kepler")))
        big = lab.triangle_results(.1,64)
        self.assertLess(big["sixth"],big["fitted"])
