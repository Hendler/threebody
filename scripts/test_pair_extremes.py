"""Equal masses in R^(n-1). Check the two strict rank reversals in side-order.md."""
from itertools import combinations
from math import dist
import unittest


def simplex(n, longest, x=0.0):
    h = 1.0 if longest else 0.5
    points = [[a, b] + [0.0]*(n-3) for a,b in [(0.5, 0), (-0.5, 0), (x, h)]]
    for j in range(3, n):
        point = [0.25 if longest else 0.5] + [0.0]*(n-2)
        point[j-1] = 2.0**(-j if longest else j-2)
        points.append(point)
    return points


def accelerations(points, alpha):
    return [[sum((q[k]-p[k])/dist(p,q)**(alpha+2) for q in points if p != q)
             for k in range(len(p))] for p in points]


def gap_second(points, alpha):
    acc = accelerations(points, alpha)

    def squared_second(i):
        return 2*sum((p-q)*(a-b) for p,q,a,b in
                     zip(points[i], points[2], acc[i], acc[2]))

    return squared_second(1)-squared_second(0)


def step(q, v, h):
    a = accelerations(q, 1)
    q = [[p+h*(w+h*f/2) for p,w,f in zip(row,speed,force)]
         for row,speed,force in zip(q,v,a)]
    v = [[w+h*(f+g)/2 for w,f,g in zip(speed,old,new)]
         for speed,old,new in zip(v,a,accelerations(q,1))]
    return q, v


class SimplexTests(unittest.TestCase):
    def test_extreme_ties_and_acceleration(self):
        for n in range(4, 8):
            for longest in (True, False):
                q = simplex(n, longest)
                edges = [dist(p,r) for p,r in combinations(q, 2)]
                self.assertEqual(len(set(edges)), len(edges)-1)
                self.assertEqual((max if longest else min)(edges), dist(q[0],q[2]))
                for alpha in (0.25, 1, 2, 3):
                    expected = 0
                    for point in q[3:]:
                        a,b,c = [dist(point,p)**(-2-alpha) for p in q[:3]]
                        expected += 0.5*c+0.25*a-0.75*b if longest else c-b
                    self.assertGreater(expected, 0)
                    self.assertAlmostEqual(gap_second(q, alpha), expected, places=10)

    def test_newtonian_reversals(self):
        for n in range(4, 7):
            for longest in (True, False):
                q = simplex(n, longest, -1e-10)
                v = [[0]*len(p) for p in q]

                def ranking():
                    return sorted(combinations(range(n), 2),
                                  key=lambda ij: dist(q[ij[0]],q[ij[1]]))

                before = ranking()
                self.assertEqual(before[-1 if longest else 0], (0 if longest else 1,2))
                for _ in range(32):
                    q,v = step(q,v,1e-5)
                after = ranking()
                self.assertEqual(after[-1 if longest else 0], (1 if longest else 0,2))
                self.assertEqual(before[:-2] if longest else before[2:],
                                 after[:-2] if longest else after[2:])
