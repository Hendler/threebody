"""Check the two-number law against particle motion and a Cartesian Laplacian."""

import cmath
from itertools import permutations, product
import json
import math
from pathlib import Path
import shutil
import subprocess
import unittest

import shape_response as response

ROOT = Path(__file__).resolve().parents[1]
# Deliberately mix the two Jacobi vectors and the three spatial axes.
MATRIX = ((.2, .2, .1, .4, .3, 0.),
          (.2, 1., -.1, .3, 1.1, -.1),
          (.1, -.1, -.6, .4, -.1, .6),
          (.4, .3, .4, .3, .2, .5),
          (.3, 1.1, -.1, .2, .6, .6),
          (0., -.1, .6, .5, .6, -1.5))


def rotations(z):
    # The 24 proper signed permutations perform the rotation average
    # exactly on quadratic forms. Both vectors get the same rotation.
    for perm in permutations(range(3)):
        sign = 1 if perm[1] == (perm[0]+1) % 3 else -1
        for a, b in product((-1, 1), repeat=2):
            yield tuple(s*z[i+k] for k in (0, 3)
                        for i, s in zip(perm, (a, b, a*b*sign)))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def apply(matrix, z):
    return tuple(dot(row, z) for row in matrix)


def bodies(z):
    return tuple((x/math.sqrt(2)-y/math.sqrt(6), -x/math.sqrt(2)-y/math.sqrt(6),
                  2*y/math.sqrt(6)) for x, y in zip(z[:3], z[3:]))


def moved_shape(z, matrix, t):
    """A position Verlet step on three particles under direct gravity."""
    q = tuple(zip(*bodies(z)))
    v = tuple(zip(*bodies(apply(matrix, z))))
    after = []
    for i, p in enumerate(q):
        a = [sum((r[j]-p[j])/math.dist(p, r)**3 for k, r in enumerate(q) if i != k)
             for j in range(3)]
        after.append([p[j]+v[i][j]*t+.5*a[j]*t*t for j in range(3)])
    a, b, c = (math.dist(after[i], after[j])**2 for i, j in [(1, 2), (0, 2), (0, 1)])
    return math.sqrt(3)*(a-b)/(a+b+c), (a+b-2*c)/(a+b+c)


def quantum_rate(z, matrix):
    """2 Im(conj(psi) H psi) / |psi|². Test with a nonuniform real envelope."""
    def psi(p):
        x, _ = response.shape(p[:3], p[3:])
        return (1+.25*x)*cmath.exp((1j*dot(p, apply(matrix, p))-dot(p, p))/2)

    pos = list(z)
    value, h = psi(pos), .001
    lap = 0j
    for i, x in enumerate(z):
        for step, weight in [(-2, -1), (-1, 16), (1, 16), (2, -1)]:
            pos[i] = x+step*h
            lap += weight*(psi(pos)-value)
        pos[i] = x
    a, b, c = zip(*bodies(z))
    V = -1/math.dist(a, b)-1/math.dist(b, c)-1/math.dist(a, c)
    return 2*((-.5*lap/(12*h*h)+V*value)/value).imag


class ShapeResponse(unittest.TestCase):
    def test_single_triangle_with_incoming_motion(self):
        # Compare velocities before/after an impulse, retaining all incoming motion.
        for z in [(.1, .5, .7, .9, .4, .3), (0., 2., 0., .1, -1., 0.), (2., 0., 0., 2., 0., 0.)]:
            initial = response.shape(z[:3], z[3:])
            kick = response.optimal((.8, 0.))
            combined = [[m+s for m, s in zip(row, change)] for row, change in zip(MATRIX, kick)]
            for q in rotations(z):
                def rate(matrix):
                    step = 1e-5
                    return (moved_shape(q, matrix, step)[0]-moved_shape(q, matrix, -step)[0])/(2*step)

                self.assertAlmostEqual(rate(combined)-rate(MATRIX), 1.6*(1-initial[0]**2),
                                       delta=2e-8)

    def test_averaged_gravity_step_and_a_counterexample_to_finite_time_closure(self):
        h = response.project(MATRIX)
        self.assertLess(math.dist(h, (.7, -.2)), 1e-14)
        for z in [(.4, .7, .2, -.2, .4, .8), (3, 0, 0, 1, -4, 1), (0, 0, 1, 1, 0, 0)]:
            def mean(matrix, t):
                rows = [moved_shape(q, matrix, t) for q in rotations(z)]
                return tuple(sum(values)/len(values) for values in zip(*rows))

            predicted = response.velocity(response.shape(z[:3], z[3:]), h)
            for matrix in (MATRIX, response.optimal(h)):
                t = 1e-5
                computed = tuple((a-b)/(2*t) for a, b in zip(mean(matrix, t), mean(matrix, -t)))
                self.assertLess(math.dist(computed, predicted), 2e-8)
            # Same starting rate. Already different after a short finite step.
            self.assertGreater(math.dist(mean(MATRIX, .01), mean(response.optimal(h), .01)), 1e-6)

    def test_schrodinger_response_for_anisotropic_quadratic_phase(self):
        h = response.project(MATRIX)
        for p in [(.4, .7, .2, -.2, .4, .8), (.8, 0, 0, 0, .3, .9)]:
            # For the chosen envelope E[R²]=3. At this radius the averaged
            # breathing term cancels, exactly as after radial integration.
            z = tuple(x*math.sqrt(3/dot(p, p)) for x in p)
            d = response.shape(z[:3], z[3:])
            velocity = response.velocity(d, h)
            expected = 6*dot(d, h)-.5*velocity[0]/(1+.25*d[0])
            actual = sum(quantum_rate(q, MATRIX) for q in rotations(z))/24
            self.assertAlmostEqual(expected, actual, delta=2e-8)

    def test_cheapest_push_has_the_required_dilation(self):
        z = (.4, .7, .2, -.2, .4, .8)
        b = response.shape(z[:3], z[3:])
        h = response.project(MATRIX)
        best = response.optimal(h, b)
        self.assertLess(math.dist(response.project(best), h), 1e-14)

        def cost(matrix):
            return sum(math.hypot(*apply(matrix, q))**2 for q in rotations(z))/(24*dot(z, z))

        limit = dot(h, h)-dot(h, b)**2
        self.assertAlmostEqual(cost(best), limit)
        self.assertGreater(cost(response.optimal(h)), limit)
        self.assertGreater(cost(MATRIX), limit)
        with self.assertRaises(ValueError):
            response.project([list(range(6))]*6)

    def test_integrating_the_entire_spring_disk(self):
        # Integrate right and left half-disks independently of the angle law.
        n = 64

        def weights(k):
            return 1 if k in (0, n) else 2+2*(k % 2)

        for t, h, spread in [(.5, (1., 0.), .5), (.9, (.4, -.6), 1), (2., (.7, .4), .5)]:
            b = response.spring(t, h, spread)
            for sign in (1, -1):
                # Composite Simpson rule for radius and angle.
                integral = 0.
                for i in range(n+1):
                    angle = math.pi*(i/n-.5)
                    for j in range(n+1):
                        r = j/n
                        d = (sign*r*math.cos(angle), r*math.sin(angle))
                        integral += weights(i)*weights(j)*r*response.density(d, b)
                p = response.nearer_a(b)
                self.assertAlmostEqual(integral*math.pi/(9*n*n), p if sign > 0 else 1-p,
                                       delta=3e-5)

    def test_initial_rate_does_not_depend_on_spread(self):
        for u, v, spread in product((-.83, 0, 1), (-.25, .6), (.1, .5, 1, 2)):
            p = response.nearer_a(response.spring(1e-5, (u, v), spread))
            self.assertAlmostEqual((p-.5)*1e5, 4*u/math.pi, delta=2e-9)

    @unittest.skipUnless(shutil.which("node"), "Node needed for the browser solver")
    def test_browser_probabilities_and_actual_3d_launch(self):
        program = """
const {springCloud,pushOrbit}=require("./web/springs.js");
const gravity=require("./web/triangle.js")();
const out=[];
for(const [t,u,v,spread] of JSON.parse(require("fs").readFileSync(0,"utf-8"))) {
  const state=pushOrbit(u,v), orbit=gravity.solve(state);
  const {x,y,a}=springCloud(t,u,v,spread);
  out.push([x,y,a,state.v,orbit.warning,orbit.frames.length,gravity.norm(orbit.J)]);
}
console.log(JSON.stringify(out));
"""
        args = [(i/13, math.cos(i), math.sin(i), (.5, 1)[i % 2]) for i in range(42)]
        result = subprocess.run(["node", "-e", program], input=json.dumps(args), cwd=ROOT,
                                capture_output=True, text=True, check=True, timeout=10)
        for (t, u, v, spread), (x, y, p, speeds, warn, frames, spin) in zip(
                args, json.loads(result.stdout), strict=True):
            b = response.spring(t, (u, v), spread)
            self.assertLess(math.dist(b, (x, y)), 1e-13)
            self.assertAlmostEqual(response.nearer_a(b), p)
            expected = apply(response.optimal((u, v)), (-math.sqrt(8), 0, 0, 0, math.sqrt(8), 0))
            for actual, row in zip(speeds, zip(*bodies(expected)), strict=True):
                self.assertLess(math.dist(actual, row), 1e-13)
            self.assertFalse(warn)
            self.assertEqual(frames, 46)
            self.assertLess(spin, 1e-12)


if __name__ == "__main__":
    unittest.main()
