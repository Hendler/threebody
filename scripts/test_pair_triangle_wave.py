"""Independent checks on the common Hamiltonian, certificate and displayed disk."""

from dataclasses import replace
from fractions import Fraction as F
import json
import math
import shutil
import subprocess
import unittest

import triangle as tr
import triangle_wave as w


class Hamiltonian(unittest.TestCase):
    def test_two_arrow_hamilton_equations_for_unequal_masses(self):
        m = (2., 3., 5.)
        u, v = (.1, 1., 2.), (2., -.8, .9)
        p, q = (.5, -.8, .4), (.9, 1.1, -.1)

        def energy(z):
            a, b, c = tr.norm(z[3:6]), tr.norm(z[:3]), math.dist(z[:3], z[3:6])
            momenta = z[6:9], z[9:], tr.add(z[6:9], z[9:])
            return sum(tr.dot(t, t)/(2*m[i])-m[j]*m[k]/length
                       for (i, j, k), length, t in zip(w.CYCLES, (a, b, c), momenta))

        def shift(i, eps):
            z = list(u+v+p+q)
            z[i] += eps
            return energy(z)

        h = 1e-5
        grad = [(shift(i, h)-shift(i, -h))/(2*h) for i in range(12)]
        origin = (7., -2., 3.)
        pair = tr.two([tr.add(origin, u), tr.add(origin, v), origin])
        self.assertLess(math.dist(pair[0], tr.scale(v, -1)), 1e-14)
        self.assertLess(math.dist(pair[1], u), 1e-14)

        def rates(p1, p2):
            vc = tr.scale(tr.add(p1, p2), -1/m[2])
            return [tr.sub(tr.scale(t, 1/m[i]), vc) for i, t in enumerate((p1, p2))]

        udot, vdot = rates(p, q)
        self.assertLess(math.dist(grad[6:], udot+vdot), 1e-9)
        acc_u, acc_v = rates(tr.scale(grad[:3], -1), tr.scale(grad[3:6], -1))
        neg_v, pos_u = tr.acceleration(m, pair)
        self.assertLess(math.dist(acc_u, pos_u), 1e-9)
        self.assertLess(math.dist(acc_v, tr.scale(neg_v, -1)), 1e-9)

    def test_known_exponential(self):
        # H exp(-s) = -(1+xyz/abc) exp(-s). The mean energy -15/14
        # agrees with Rebane and Yusupov's one-exponential example.
        mode = w.Mode(F(1), F(-1), w.Poly({w.ZERO: 1}))
        residual = w.residual(mode)
        self.assertEqual(residual, w.X*w.Y*w.Z*(-1))
        norm = w.integral(w.WEIGHT, 2)
        self.assertEqual(norm, F(7, 32))
        self.assertEqual(mode.energy+w.integral(residual, 2)/norm, F(-15, 14))

    def test_side_operator_against_nine_cartesian_derivatives(self):
        for mode in w.load():
            for xyz in ([[1., .2, .1], [.4, 2., 1.], [.4, -1., .9]],
                        [[1., 0., -1.], [3., 4., -.2], [-.1, 1.2, .5]]):
                def sides():
                    return [math.dist(xyz[j], xyz[k]) for _, j, k in w.CYCLES]

                def value():
                    a, b, c = sides()
                    s = (a+b+c)/2
                    return mode.poly.at(s-a, s-b, s-c)*math.exp(-float(mode.decay)*s)

                f, lap, h = value(), 0., .002
                for point in xyz:
                    for i, x in enumerate(point):
                        for step, weight in [(-2, -1), (-1, 16), (1, 16), (2, -1)]:
                            point[i] = x+step*h
                            lap += weight*(value()-f)/(12*h*h)
                        point[i] = x
                a, b, c = sides()
                s = (a+b+c)/2
                H = -lap/(2*f)-(1/a+1/b+1/c)
                r = w.residual(mode).at(s-a, s-b, s-c)
                side = float(mode.energy)+r*math.exp(-float(mode.decay)*s)/(a*b*c*f)
                self.assertAlmostEqual(H, side, delta=2e-8)


class Certificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modes = w.load()
        cls.ref = w.certify(cls.modes)

    def test_moments_and_singular_integrals(self):
        self.assertEqual(w.half_moment((1, 0, 0)), F(1, 4))
        for key in ((3, 2, 1), (7, 2, 0), (1, 8, 2), (0, 0, 0)):
            i, j, k = key
            self.assertEqual(w.half_moment(key)+w.half_moment((j, i, k)), w.moment(key))
            p = w.Poly({key: 1})
            full = w.integral(p, F(4, 3))
            self.assertEqual(w.inverse_integral(w.WEIGHT*p, F(4, 3)), (full, full))
        with self.assertRaises(ValueError):
            w.inverse_moment((0, 0, 0))
        lo, hi = w.ZETA
        self.assertAlmostEqual(float(lo), math.pi**2/6, delta=1e-15)
        self.assertLess(hi-lo, F(1, 10**28))

    def test_preparations_cannot_be_replaced_silently(self):
        u, v = self.modes
        for wrong in (replace(v, decay=F(1)), replace(v, energy=F(-1)),
                      replace(v, poly=v.poly*(-1)), replace(v, poly=v.poly+w.X)):
            with self.assertRaises(ValueError):
                w.certify((u, wrong))

    def test_cycle_and_phase_separation(self):
        self.assertAlmostEqual(self.ref.amplitude, .136393145469844, delta=1e-14)
        self.assertAlmostEqual(self.ref.rate, .000455948173436, delta=1e-14)
        self.assertLess(w.RESIDUAL*w.HORIZON+w.ROUNDING, F(1, 200))
        peak = math.pi/(2*float(w.OMEGA))
        self.assertLess(4*peak, w.HORIZON)
        for t in (0., peak, 3*peak, 10.2):
            p, err = w.predict(t, 1, self.ref)
            q, err2 = w.predict(t, -1, self.ref)
            self.assertAlmostEqual(p+q, 1)
            self.assertEqual(err, err2)
            self.assertEqual(w.predict(t, 0, self.ref), (.5, 0.))
            if t == peak:
                self.assertGreater(p-err-q-err, .27)
        for t, sign in [(10.20001, 1), (-.00001, 1), (math.nan, 1), (1, 2)]:
            with self.assertRaises(ValueError):
                w.predict(t, sign, self.ref)

    @unittest.skipUnless(shutil.which("node"), "Node needed for the browser simulation")
    def test_displayed_disk_including_its_jacobian(self):
        # Independent polar quadrature. Cluster nodes near collinear triangles.
        code = """
const model=require("./web/triangleWave.js")(JSON.parse(require("fs").readFileSync(0,"utf8")));
const assert=require("node:assert/strict");
const n=96,m=3*n;
let base=0, beat=0, positive=0;
for(let i=0;i<n;i++) {
  const s=(i+.5)/n, r=1-s*s, weight=2*s*r*2*Math.PI/(m*n);
  for(let j=0;j<m;j++) {
    const a=(j+.5)*2*Math.PI/m,x=r*Math.cos(a),y=r*Math.sin(a);
    const sides=model.locate((1+x)/2,(1-y)/2);
    const [p,q]=model.components(...sides);
    assert(p>=Math.abs(q));
    base+=weight*p;
    beat+=weight*q;
    if (x>0) positive+=weight*q;
    assert.equal(x>0,sides[1]<sides[0]);
    const [u,v]=model.point(sides);
    assert(Math.hypot(2*u-1-x,1-2*v-y)<1e-13);
  }
}
for (const lengths of [[0,1,1],[1,0,1],[1,1,0],[1,1,1],[3,4,5],[.5,.5,1]]) {
  const sides=model.locate(...model.point(lengths));
  const pts=model.vertices(sides);
  for (let i=0;i<3;i++) {
    const [x,y]=pts[(i+1)%3],[u,v]=pts[(i+2)%3];
    assert(Math.abs(Math.hypot(x-u,y-v)-sides[i])<3e-8);
  }
}
assert.throws(()=>model.point([1,2,7]));
assert.throws(()=>model.stats(10.21,1));
assert.throws(()=>model.stats(1,3));
console.log(JSON.stringify([base,beat,positive,model.stats(model.peak,1)]));
"""
        result = subprocess.run(["node", "-e", code], input=json.dumps(w.configuration()),
                                cwd=w.ROOT, text=True, check=True, capture_output=True, timeout=10)
        total, cross, amplitude, peak = json.loads(result.stdout)
        self.assertAlmostEqual(total, 1., delta=.0001)
        self.assertAlmostEqual(cross, 0., delta=1e-12)
        self.assertAlmostEqual(amplitude, self.ref.amplitude, delta=.00001)
        self.assertAlmostEqual(peak["a"], .5+self.ref.amplitude)


if __name__ == "__main__":
    unittest.main()
