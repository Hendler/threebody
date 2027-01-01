"""Recovery, ambiguity, sampling and conditioning of the triangle detector."""
import json
import math
from itertools import permutations
from pathlib import Path
import random
import shutil
import subprocess
import unittest

import detector as det
import detector_lab as lab
import forced_motion as fm
from triangle import add, dot, norm, scale, sub


class TriangleDetector(unittest.TestCase):
    def test_moving_source_using_measured_differences(self):
        model = lab.model()
        # Asymmetric launches, freely evolved four-body system. A common
        # acceleration is unobservable and is deliberately added to all probes.
        for time in (0.,.14,.31):
            pos,vel = fm.simulate_state(model,time,32)
            current = fm.Model(tuple(fm.Body(b.mass,x,v) for b,x,v in zip(model.bodies,pos,vel)))
            obs = [add(a,(2.,-3.,4.)) for a in lab.readings(current)]
            for perm in permutations(range(3)):
                fit = det.locate([pos[i] for i in perm],[obs[i] for i in perm])
                self.assertLess(math.dist(fit.position,pos[3]),1e-10)
                self.assertAlmostEqual(fit.mu,lab.MU,delta=1e-10)
                self.assertLess(fit.misfit,1e-10)

    def test_one_tie_both_sides_of_observing_plane(self):
        probes = [(0.,0.,0.),(2.,0.,0.),(.3,1.7,0.)]
        for height in (-3.,-.2,.8,7.):
            s = (1.,-1.,height)
            obs = det.field(s,probes)
            for perm in permutations(range(3)):
                fit = det.locate([probes[i] for i in perm],[obs[i] for i in perm])
                self.assertEqual(fit.method,"two planes")
                self.assertLess(math.dist(fit.position,s),1e-10)
                self.assertAlmostEqual(fit.mu,1.,delta=1e-10)

    def test_ambiguous_family_and_one_impulse(self):
        points = lab.POINTS
        def axial(z):
            mass = (z*z+1/3)**1.5
            return tuple(scale(p,mass) for p in det.field((0.,0.,z),points))
        for z in (-3.,1.6,9.):
            for a,b in zip(det.differences(axial(z)),det.differences(axial(1.))):
                self.assertLess(math.dist(a,b),1e-13)
            with self.assertRaisesRegex(det.Unresolved,"equal distances"):
                det.locate(points,axial(z))
        recovered = lab.scenario("axis",pulse=True)
        self.assertLess(math.dist(recovered.position,lab.SOURCES["axis"]),1e-10)
        self.assertAlmostEqual(recovered.mu,lab.MU,delta=1e-10)
        # Arbitrary circumcenter and a reversed sign. Here normal points +x.
        pts = ((2.,1.,1.),(2.,-1.,1.),(2.,1.,-1.))
        src = (-2.,0.,0.)
        d = sub(src,pts[0])
        k = norm(d)**-3
        jump = scale(sub(scale(d,3*d[0]/dot(d,d)),(1.,0.,0.)),k)
        self.assertLess(math.dist(det.locate(pts,det.field(src,pts),jump=jump).position,src),1e-12)

    def test_inconsistent_kick_rejected(self):
        readings = lab.readings(lab.model("axis"))
        with self.assertRaisesRegex(det.Unresolved,"jerk jump"):
            det.locate(lab.POINTS,readings,jump=(0.,.1,0.))

    def test_location_bound_with_known_pair_budget(self):
        rng = random.Random(788)
        for mode in ("offset","near"):
            x = lab.SOURCES[mode]
            data = lab.readings(lab.model(mode))
            for _ in range(45):
                err = 1e-5
                offsets = [scale(det.unit([rng.gauss(0,1) for _ in range(3)]),err/2)
                           for p in data]
                readings = tuple(map(add,data,offsets))
                fit = det.locate(lab.POINTS,readings,noise=err)
                self.assertLessEqual(math.dist(fit.position,x),fit.bound)
        self.assertGreater(lab.scenario("near",1e-5).bound,25*lab.scenario("offset",1e-5).bound)

    def test_no_signal_invalid_geometry_and_inconsistent_data(self):
        pts = lab.POINTS
        obs = det.field(lab.SOURCES["offset"],pts)
        with self.assertRaises(det.Unresolved):
            lab.scenario("none")
        with self.assertRaises(det.Unresolved):
            det.locate(pts,det.field((3.,2.,0.),pts))
        with self.assertRaises(det.Unresolved):
            det.locate(pts,obs,noise=1.)
        with self.assertRaises(det.Unresolved):
            det.locate([pts[0],pts[1],pts[1]],obs)
        with self.assertRaises(det.Unresolved):
            det.locate(pts,[add(d,(0,.01*i,0)) for i,d in enumerate(obs)])
        with self.assertRaises(ValueError):
            det.locate(pts,obs,noise=-1)
        with self.assertRaises(ValueError):
            det.locate(pts,obs,noise=.01,jump=(0,0,0))

    def test_differencing_noise_cost_and_grid_refinement(self):
        s = lab.SOURCES["offset"]
        for dt in (.02,.01,.005):
            self.assertLess(math.dist(lab.from_tracks(dt,4),lab.from_tracks(dt,8)),1e-7)
        smooth = [math.dist(s,lab.from_tracks(h)) for h in (.02,.01,.005)]
        self.assertTrue(all(3.9 < a/b < 4.1 for a,b in zip(smooth,smooth[1:])))
        noisy = [math.dist(s,lab.from_tracks(h,perturbation=1e-10)) for h in (.02,.01,.005)]
        self.assertGreater(noisy[-1],4*noisy[0])

    @unittest.skipUnless(shutil.which("node"),"Node required to compare browser solver")
    def test_browser_estimates_and_bounds(self):
        cases = [(m,False,n) for m in lab.SOURCES for n in (0.,1e-7,1e-5)
                 if m!="tie" or not n] + [("axis",True,0.)]
        code = """const run = require('./web/detector.js').detectorScenario;
        console.log(JSON.stringify(JSON.parse(process.argv[1]).map(args=>run(...args))));"""
        results = json.loads(subprocess.check_output(["node","-e",code,json.dumps(cases)],
                              cwd=Path(__file__).resolve().parents[1],text=True,timeout=10))
        for (m,pulse,n),row in zip(cases,results,strict=True):
            try:
                fit = lab.scenario(m,n,pulse)
            except det.Unresolved:
                self.assertIsNone(row["estimate"])
                continue
            self.assertLess(math.dist(row["estimate"],fit.position),1e-9)
            self.assertAlmostEqual(row["inferredMass"],fit.mu,delta=1e-9)
            if n:
                self.assertAlmostEqual(row["bound"],fit.bound,delta=1e-9)
