"""Exercise the two shape experiments, including independent probability checks."""

import json
import math
from pathlib import Path
from random import Random
import shutil
import subprocess
import unittest
from fractions import Fraction

import certify_lineup as cert
import first_lineup
import focus


ROOT = Path(__file__).resolve().parents[1]


def javascript(code):
    data = subprocess.check_output(["node", "-e", code], text=True, cwd=ROOT)
    return json.loads(data)


class CollisionTests(unittest.TestCase):
    def test_certified_first_events(self):
        endpoints = list(cert.verify())
        self.assertEqual([(x, m) for x, m, _ in endpoints],
                         [("0.03354879058", "B"), ("0.03354879059", "A")])
        self.assertEqual(Fraction(endpoints[1][0])-Fraction(endpoints[0][0]), Fraction(1, 10**11))

    def test_rounding_and_domains(self):
        for i in (-17, -2, 0, 3, 15):
            for j in (1, 3, 7):
                x, y = cert.exact(i)/3, cert.exact(j)/7
                for val, actual in [(x*y, Fraction(i*j, 21)), (x/y, Fraction(i*7, j*3))]:
                    self.assertLessEqual(val.lo, actual*cert.UNIT)
                    self.assertGreaterEqual(val.hi, actual*cert.UNIT)
                root = y.sqrt()
                self.assertLessEqual(root.lo**2*7, cert.UNIT**2*j)
                self.assertGreaterEqual(root.hi**2*7, cert.UNIT**2*j)
        with self.assertRaises(ValueError):
            cert.ONE / cert.Interval(0, 1)
        with self.assertRaises(ValueError):
            cert.exact(-1).sqrt()

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_browser_first_events(self):
        rows = javascript("""
          const simulate = require("./web/lineup.js"), cases = [];
          for (const heavy of [false,true]) for (const x of [.001,.02,.033,.034,.05,.30,.50]) {
            const {m,frames,middle} = simulate(heavy,x);
            if (!frames.every((f,i)=>i===0 || f.t>=frames[i-1].t-1e-12)) throw Error("clock");
            const {c,t,up} = frames.at(-1);
            cases.push([m,x,middle,c,t,up]);
          }
          console.log(JSON.stringify(cases));
        """)
        for m, x, middle, ab, t, up in rows:
            exact = first_lineup.first(m, x, ds=1/256)
            a, b, c = first_lineup.lengths(m, exact)
            self.assertEqual("A" if a > b else "B", middle)
            self.assertAlmostEqual(ab, c, delta=1e-9)
            self.assertAlmostEqual(t, exact[-1], delta=2e-9)
            self.assertAlmostEqual(up, 1 if a > b else -1, delta=1e-10)


class FocusTests(unittest.TestCase):
    def test_limits_and_inverse_budget(self):
        self.assertAlmostEqual(focus.optimum(1)[2], .75+.5/math.pi)
        for spread in (.5, 1., 3.):
            for q, margin in [(.1, .6), (.75, -.5), (.92, .99)]:
                k = spread*(q+margin)/math.sqrt((1-q*q)*(1-margin*margin))
                _, _, p = focus.optimum(k, margin, spread)
                self.assertAlmostEqual(p, focus.semicircle(q))
        for args in [(-1,), (1, 1), (1, -.4, 0), (float("nan"),)]:
            with self.assertRaises(ValueError):
                focus.optimum(*args)

    def test_gravity_estimates(self):
        self.assertEqual(focus.gravity(0)[2:], (.5, .5))
        self.assertGreater(focus.gravity(10)[1], .958)
        self.assertGreater(focus.gravity(25)[1], .9935)
        for k in (.01, .5, 1, 10, 25):
            t, free, _, ceiling = focus.gravity(k, 0)
            self.assertAlmostEqual(free, focus.optimum(k)[2])
            self.assertLessEqual(free, ceiling)
            # Direct midpoint quadrature of the three individual standard deviations.
            n = 600
            cost = math.fsum(1/math.sqrt(1+r*r+j*math.sqrt(3)*r*t*k)
                             for i in range(n) for r in [(i+.5)/n] for j in (-1, 0, 1))
            self.assertLess(cost*math.sqrt(1-2/math.pi)/n, focus.CONSTANT)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_browser_caps_and_optimizer(self):
        rows = javascript("""
          const {springCloud,bestSpring} = require("./web/springs.js"), rows=[];
          for (const k of [0,.45,1]) for (const width of [.5,1]) for(const tau of [-.5,0,.35,.9]) {
            const best=bestSpring(k,width,tau);
            let peak=0;
            for(let n=0;n<=60;n++) for(let j=0;j<=15;j++) {
              const h=2*Math.PI*j/16;
              const p=springCloud(n*Math.PI/60,k*Math.cos(h),k*Math.sin(h),width,tau).a;
              peak=Math.max(p,peak);
            }
            rows.push([k,width,tau,best,peak,springCloud(best.time,k,0,width,tau).a]);
          }
          console.log(JSON.stringify(rows));
        """)
        for k, width, tau, best, peak, attained in rows:
            t, _, p = focus.optimum(k, tau, width)
            self.assertAlmostEqual(t, best["time"])
            self.assertAlmostEqual(p, best["a"])
            self.assertLessEqual(peak, p+1e-12)
            self.assertAlmostEqual(attained, p)

    def test_direct_gaussian_draws(self):
        # Independent position draws in all six coordinates, including a
        # non-axis-aligned symmetric competitor with the same squared norm.
        rand = Random(2037)
        n = 9000
        cuts = (0., .5, .85)
        scores = [[], []]
        for _ in range(n):
            z = [rand.gauss(0, 1) for _ in range(6)]
            noise = [rand.gauss(0, 1) for _ in range(6)]
            first, second = z[:3], z[3:]
            for dest, kick in zip(scores, [second+first, z[::-1]]):
                q = [a+(b+c)/math.sqrt(2) for a, b, c in zip(z, kick, noise)]
                dest.append(2*sum(q[i]*q[i+3] for i in range(3))/sum(a*a for a in q))
        for cut in cuts:
            expected = focus.optimum(1, cut)[2]
            hits = [sum(x > cut for x in d)/n for d in scores]
            self.assertAlmostEqual(hits[0], expected, delta=.016)
            self.assertLess(hits[1], expected-.1)
