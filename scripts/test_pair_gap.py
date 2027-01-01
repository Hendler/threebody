"""Regress physical quantities, including cancellation and whole-motion recovery."""
import math
import unittest

import gap
import gap_benchmark as bench
import triangle as tr


class GapTests(unittest.TestCase):
    def test_complete_motion(self):
        for name in ("tilt","pass","ring"):
            case = tr.presets()[name]
            m,x,v = (case[key] for key in ("m","x","v"))
            p,r,origin = gap.from_cartesian(m,x)
            dp,dr,velocity = gap.from_cartesian(m,v)
            for a,b in zip(x,gap.cartesian(m,p,r,origin)):
                self.assertLess(math.dist(a,b),1e-14)
            # Independent direct Cartesian acceleration at release.
            direct = [[sum(m[j]*(x[j][k]-row[k])/math.dist(row,x[j])**3
                           for j in range(3) if i != j) for k in range(3)] for i,row in enumerate(x)]
            acc = gap.cartesian(m,*gap.acceleration(m,p,r))
            for a,b in zip(direct,acc):
                self.assertLess(math.dist(a,b),1e-14)
            fit = gap.integrate(m,(p,r,dp,dr),0.1,64)
            ref = bench.reference(m,(p,r,dp,dr),0.1,4,16)
            for a,b in zip(fit,ref):
                self.assertLess(math.dist(a,b),1e-10)

    def test_exchange_and_duality(self):
        z = (1.,0.,0.)
        for p in ((1.,1.,2.),(0.,.5,0.),(1e-14,1e-16,-1e-15),(.0005,.0001,0.),(.000501,0.,0.)):
            a,b = gap.fields(p,z)
            c,d = gap.fields(tr.scale(p,-1),z)
            e,f = gap.fields(z,p)
            self.assertEqual(a,c)
            self.assertEqual(b,tr.scale(d,-1))
            self.assertEqual((a,b),(f,e))

    def test_small_tide_survives_rounding(self):
        self.assertLess(bench.truncation_bound(),1e-17)
        # Direct subtraction erases the entire effect in this aligned example.
        q = (1e-18,0.,0.)
        z = (1.,0.,0.)
        self.assertEqual(gap.fields(q,z,"direct")[1],tr.ZERO)
        for method in ("shared","symmetric","battin"):
            tide = gap.fields(q,z,method)[1]
            self.assertLess(abs(tide[0]+2e-18),2e-33)
        medians = bench.snapshot_errors(10**9)
        self.assertGreater(medians["direct"],1e-9)
        self.assertLess(medians["shared"],1e-15)

    def test_orbit_and_unequal_pair(self):
        errors = bench.circular_errors(10**9,256)
        self.assertLess(errors["shared"],3e-12)
        self.assertGreater(errors["direct"],100*errors["shared"])
        row = bench.tilted_errors(10**12,1)[0]
        self.assertLess(row["shared"],1e-9)
        self.assertLess(row["battin"],1e-9)
        self.assertGreater(row["direct"],1e-8)

    def test_singularities(self):
        for method in gap.METHODS:
            with self.assertRaises(ValueError):
                gap.fields((1,0,0),(1,0,0),method)
        with self.assertRaises(ValueError):
            gap.acceleration((1,2,3),tr.ZERO,(0,0,1))
