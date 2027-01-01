"""Accuracy, work, limits and browser parity for the force-only solver."""
import json
import math
import shutil
import subprocess
import unittest
from unittest.mock import patch

import build_demo
import curve_lab as lab
import fitted_orbit as fit
import spin_step as spin
import triangle as tr


def initial(case):
    return tr.State.from_model(tr.model_for(case))


class SpinStep(unittest.TestCase):
    def test_rigid_rotation_with_drift_and_force_count(self):
        case = lab.triangle_case(0.)
        case['m'] = (.5, 1., 1.5)
        start = initial(case)
        with patch.object(tr, 'acceleration', wraps=tr.acceleration) as count:
            trajectory = list(spin.path(start, 1.2, 40, math.sqrt(3)))
        self.assertEqual(count.call_count, 43)
        self.assertEqual(len(trajectory), 41)
        for i,state in enumerate(trajectory):
            self.assertEqual(state.origin, tr.add(start.origin,tr.scale(start.velocity,i*(1.2/40))))
            theta = math.sqrt(3)*i*1.2/40
            for a,b in zip(start.edges+start.rates, state.edges+state.rates,strict=True):
                x,y,z = a
                ref = (x*math.cos(theta)-y*math.sin(theta), x*math.sin(theta)+y*math.cos(theta), z)
                self.assertLess(math.dist(ref,b),4e-13)

    def test_full_convergence_and_zero_frequency(self):
        case = tr.presets()["tilt"].copy()
        case["duration"] = .7
        start = initial(case)
        expected = fit.reference(case, 48)
        for w in (0., .7, 1.9):
            errors = []
            for n in (24,48,96):
                s = spin.integrate(start,case["duration"],n,w)
                errors.append(fit.error((s.edges,s.rates),expected,start))
            for a,b in zip(errors,errors[1:]):
                self.assertTrue(10 < a/b < 23, errors)

    def test_nudge_detuning_and_crossover(self):
        case, data = lab.triangle_case(.001), lab.formation(.001)
        row = lab.triangle_results(.001,64)
        self.assertAlmostEqual(row["spin"],.00029083,delta=2e-7)
        self.assertLess(row["spin"],row["fitted"])
        self.assertTrue(3.95 < lab.triangle_results(.002,64)["spin"]/row["spin"] < 4.05)
        self.assertAlmostEqual(lab.spin_error(case,data,64,ratio=1.01),.3562,delta=.0001)
        self.assertGreater(lab.spin_error(case,data,64,ratio=0),19)
        big = lab.triangle_results(.1,64)
        self.assertGreater(big["spin"],big["sixth"])
        moon = lab.results(0.,64)
        self.assertLess(moon["kepler"],moon["spin"])
        self.assertLess(moon["spin"],moon["fitted"])

    def test_vertical_square_has_a_second_frequency(self):
        # A unit square with alternate vertical velocities +1 and -1.
        # Compute the linear operator at one corner directly from the three
        # other masses and compare the one-step derivative with the exact mode.
        distances = (1.,math.sqrt(2),1.)
        spin2 = sum((1-x)/r**3 for x,r in zip((0,-1,0),distances))
        mode = sum((1-y)/r**3 for y,r in zip((-1,1,-1),distances))
        self.assertAlmostEqual(spin2,2+1/math.sqrt(2))
        self.assertEqual(mode,4.)
        w = math.sqrt(spin2)
        for h in (.1,.05,.025):
            prediction = (math.sin(w*h) + h*h/3*(spin2-mode)*math.sin(w*h/2))/w
            exact = math.sin(math.sqrt(mode)*h)/math.sqrt(mode)
            coefficient = (spin2-mode)*(spin2+6*mode)/720
            self.assertAlmostEqual((prediction-exact)/h**5,coefficient,delta=.0001)

    def test_parameter_domain(self):
        self.assertEqual(spin.coefficients(0.),(1/12,1/12))
        start = initial(lab.triangle_case(.001))
        for h,n,w in ((0,1,1), (1,0,0), (1,1,math.pi), (1,1,-1), (1,1,math.nan)):
            with self.assertRaises(ValueError):
                spin.integrate(start,h,n,w)

    @unittest.skipUnless(shutil.which("node"),"Node needed to compare browser states")
    def test_browser_states_including_wrong_frequency(self):
        data = lab.configuration()
        tests = []
        for e,inputs in zip(lab.ECCENTRICITIES,data["moon"],strict=True):
            tests.append((inputs,initial(fit.satellite(eccentricity=e)),1))
        for d,inputs in zip(lab.NUDGES,data["triangle"],strict=True):
            for ratio in (1,1.01):
                tests.append((inputs,initial(lab.triangle_case(d)),ratio))
        js = """
const path=require("./web/spin-step.js");
const cases=JSON.parse(require("fs").readFileSync(0,"utf8"));
console.log(JSON.stringify(cases.map(([c,r])=>[32,64,128,256].map(n=>path(c,n,r).at(-1)))));
"""
        out = subprocess.run(["node","-e",js],cwd=build_demo.ROOT,
                             input=json.dumps([(data,r) for data,_,r in tests]),
                             text=True,capture_output=True,check=True,timeout=15)
        for (inputs,start,ratio),rows in zip(tests,json.loads(out.stdout),strict=True):
            t = inputs["duration"]
            for n,row in zip(lab.GRIDS,rows,strict=True):
                want = spin.integrate(start,t,n,ratio*2*math.pi/t)
                for jsvec,pyvec in zip(row["x"]+row["v"],want.edges+want.rates,strict=True):
                    self.assertLess(math.dist(jsvec,pyvec),2e-10)
