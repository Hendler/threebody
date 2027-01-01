"""PHEMU15 selection, sky geometry, shared field and Jovian propagation."""

from collections import Counter
import json
import math
import shutil
import statistics
import subprocess
import unittest

import jupiter_check as jc
import jupiter_source as source
import planet_check as pc


class Measurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(jc.DATA.read_text())
        cls.archive = json.loads(jc.RESULTS.read_text())

    def test_all_qualified_two_coordinate_occultations(self):
        first = ("ARM 2o1 2014 12 12 23 43  8.80  -0.1194 -0.4123   0.0071 0.0088 "
                 "-0.0022 -0.0071 0.4292 196.145 0 0.6104 <a>")
        rows = list(source.select([first, first.replace("2o1","2e1"), first.replace("2o1","2o3"),
                                   first.replace(" 0 0.6104"," 1 0.6104"), first[:62]]))
        self.assertEqual(len(rows), 1)
        saved = self.raw["observations"]
        self.assertEqual(vars(rows[0]), {k: saved[0][k] for k in vars(rows[0])})
        self.assertEqual(Counter(o["pair"] for o in saved), {"2o1":86, "1o2":14})
        self.assertEqual(len({o["station"] for o in saved}), 49)
        self.assertEqual(len({o["utc"][:10] for o in saved}), 39)
        self.assertEqual(len({(o["utc"], o["station"]) for o in saved}), 100)
        self.assertEqual({o["utc"][:7] for o in saved}, self.raw["starts"].keys())
        for row in saved:
            self.assertTrue(1900 < row["light"] < 3200)
            for edge, sign in zip(row["frames"], (-1,1), strict=True):
                dt = edge["elapsed"]-row["elapsed"] + edge["light"]-row["light"]
                self.assertAlmostEqual(dt, sign*jc.SPAN, delta=.00001)

    def test_reference_projection_and_foreground_direction(self):
        rows = self.raw["observations"]
        for r,e in zip(rows, self.archive["events"], strict=True):
            self.assertEqual((r["station"],r["utc"]), (e["site"],e["utc"]))
            self.assertLess(math.dist(jc.apparent(r,r["jpl"]), e["forecasts"]["jpl"]), .00001)
            other = {**r, "pair":"2o1" if r["pair"]=="1o2" else "1o2"}
            self.assertEqual([ -x for x in jc.apparent(other,r["jpl"]) ], list(jc.apparent(r,r["jpl"])))
            self.assertAlmostEqual(math.dist(e["xy"], e["forecasts"]["lainey"]),
                                   1000*math.hypot(*r["residual"]), places=7)
        self.assertGreater(max(math.dist(jc.apparent(r,r["jpl"]), jc.apparent(r,r["jpl"],False))
                               for r in rows), 10)
        with self.assertRaises(ValueError):
            jc.apparent({**r, "pair":"1e2"},r["jpl"])

    def test_all_reported_statistics_and_two_controls(self):
        events = self.archive["events"]
        for name, s in self.archive["scores"].items():
            shifts = [math.dist(e["forecasts"][name],e["forecasts"]["six"]) for e in events]
            misses = [math.dist(e["forecasts"][name],e["xy"]) for e in events]
            daily = [statistics.median(m for m,e in zip(misses, events) if e["utc"].startswith(day))
                     for day in {e["utc"][:10] for e in events}]
            self.assertAlmostEqual(statistics.median(daily), s["daily"], delta=.00001)
            self.assertAlmostEqual(max(shifts), s["vsFull"]["maximum"], delta=.00002)
            self.assertAlmostEqual(sorted(misses)[94], s["miss"]["p95"], delta=.00001)
            self.assertAlmostEqual(statistics.median(misses), s["miss"]["median"], delta=.00001)
        self.assertLess(max(math.dist(e["forecasts"]["center"],e["forecasts"]["minimax"])
                            for e in events), .003)
        self.assertEqual(sum(math.dist(e["forecasts"]["minimax"],e["xy"]) <
                             math.dist(e["forecasts"]["twelve"],e["xy"]) for e in events), 66)
        self.assertEqual(self.archive["span"], jc.SPAN)

    def test_worst_error_on_axis_for_every_scale(self):
        # Use the force components themselves, including sideways directions.
        for r in (0, self.archive["maxInitialRatio"], .25, .9, .999):
            p, q = 1-r, 1+r
            optimal = 1/(1+r*r)
            for k in (-1.2, 0, .25, optimal, 1, 1.75):
                worst = max(abs(1-k*p*p), abs(1-k*q*q))
                if k == 1:
                    self.assertAlmostEqual(worst, r*(2+r))
                if k == optimal:
                    self.assertAlmostEqual(worst, 2*r/(1+r*r))
                measured = []
                for offset in (0, r/2, r):
                    for j in range(-20, 21):
                        x = 1+offset*j/20
                        y = offset*math.sqrt(1-(j/20)**2)
                        t = math.hypot(x, y)
                        g = (x/t**3, y/t**3)
                        measured.append(math.dist((k, 0), g)/math.hypot(*g))
                self.assertAlmostEqual(max(measured), worst, places=12)


@unittest.skipUnless(shutil.which("node"), "Node needed to check the dynamics")
class Jupiter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(jc.DATA.read_text())
        cls.archive = json.loads(jc.RESULTS.read_text())

    def javascript(self, program, argument=None):
        prefix = 'const m=require("./scripts/solar_system.js")();\n'
        source = prefix+'const a='+json.dumps(argument)+';\n'+program
        return json.loads(subprocess.check_output(["node","-e",source],cwd=pc.SOLVER.parent.parent,
                                                  text=True,timeout=12))

    def test_optimal_constant_on_balls(self):
        radii = [0, self.archive["maxInitialRatio"], .1, .25, .5, .99]
        scales = self.javascript("console.log(JSON.stringify(a.map(r=>m.sharedScale(25*r*r,25))))", radii)
        for r,k in zip(radii, scales, strict=True):
            bound = 2*r/(1+r*r)
            for j in range(101):
                cosine = j/50-1
                x,y = 1+r*cosine, r*math.sqrt(1-cosine*cosine)
                t = math.hypot(x,y)
                error = math.hypot(k*t*t - x/t, y/t)
                self.assertLessEqual(error, bound+1e-14)
                if j in (0,100):
                    self.assertAlmostEqual(error, bound, places=12)
            for other in (k-.01,k+.01):
                self.assertGreater(max(abs(1-other*t*t) for t in (1-r,1+r)), bound)

    def test_figure_is_gradient_of_the_j2_j4_potential(self):
        r = [405000, -83000, 120300]
        js = """const z=m.jupiterAxes(5500);
        console.log(JSON.stringify([z.z,m.jupiterFigure(a,z)]))"""
        axis, pull = self.javascript(js, r)
        def potential(s):
            d = math.hypot(*s)
            z = sum(x*y for x,y in zip(axis,s))/d
            q = (71492/d)**2
            p2,p4 = (3*z*z-1)/2, (35*z**4-30*z*z+3)/8
            return -q*(.014696572*p2-.000586609*q*p4)/d
        for i in range(3):
            l,u = r.copy(),r.copy()
            l[i]-=1
            u[i]+=1
            self.assertAlmostEqual(pull[i],(potential(u)-potential(l))/2,delta=2e-24)

    def test_same_acceleration_and_opposite_reaction(self):
        jobs = [next(jc.jobs(self.raw["starts"],[("2015-03",100)],stage,384))
                for stage in ("twelve","minimax")]
        js = """console.log(JSON.stringify(a.map(j=>{
          const y=j.states.map(x=>x.slice(0,3)).concat(j.states.map(x=>x.slice(3)));
          return m.rate(y,j.mu,j.j2000,j.options).slice(j.mu.length);
        })))"""
        dropped, shared = self.javascript(js, jobs)
        self.assertEqual(dropped[:3],shared[:3])
        q = jobs[1]["states"]
        mu = jobs[1]["mu"]
        d = math.hypot(*q[3][:3])
        r = max(math.hypot(*p[:3]) for p in q[4:])
        for i in range(3):
            acc = mu[3]*q[3][i]/(d*(r*r+d*d))
            for k in (4,5):
                self.assertAlmostEqual(shared[k][i]-dropped[k][i], acc, delta=3e-20)
            recoil = -(mu[4]+mu[5])*acc/mu[3]
            self.assertAlmostEqual(shared[3][i]-dropped[3][i], recoil, delta=3e-22)

    def test_march_observations_and_playback_edges(self):
        data = dict(starts=self.raw["starts"],
                    observations=[o for o in self.raw["observations"] if o["utc"].startswith("2015-03")])
        computed = jc.summarize(data, *jc.compute(data, stages=jc.PLAYBACK))
        saved = [e for e in self.archive["events"] if e["utc"].startswith("2015-03")]
        self.assertEqual(len(saved), 37)
        for o,s in zip(computed["events"], saved, strict=True):
            for k in jc.PLAYBACK:
                self.assertLess(math.dist(o["forecasts"][k], s["forecasts"][k]), .0002)
                for p,q in zip(o["edges"][k],s["edges"][k],strict=True):
                    self.assertLess(math.dist(p,q), .0002)


if __name__ == "__main__":
    unittest.main()
