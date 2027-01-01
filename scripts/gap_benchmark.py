"""Reproduce the gap experiment. The oracle uses independent Cartesian arithmetic."""
from decimal import Decimal as D, localcontext
from fractions import Fraction
from itertools import combinations
from math import cos, dist, hypot, sin, sqrt
from statistics import median

from gap import LIMIT, METHODS, dot, fields, integrate

STEPS = 512
RATIOS = (10**3,10**6,10**9,10**12)


def truncation_bound():
    """Bound on each field's relative truncation error, before rounding."""
    s = Fraction(1,1000)
    terms = [Fraction(1)]
    for n in range(1,8):
        terms.append(terms[-1]*(2*n+1)/(2*n))
    bound = (terms[6]+2*terms[7])*s**6/(1-Fraction(8,7)*s*s)
    if float(s) != LIMIT or not bound < Fraction(1,10**17):
        raise ArithmeticError("shortcut has changed, recheck field error")
    return bound


def orbit(ratio):
    """Exact rotating collinear solution. Observe after one radian."""
    d = 1/ratio
    a = d*d/4
    pair = d**3*(3+a)/((1-a)**2-d**3*(1+a))
    spin = sqrt((1+pair)*(1+a))/(1-a)
    state = ((d/2,0.,0.),(1.,0.,0.),(0.,spin*d/2,0.),(0.,spin,0.))
    return (pair/2,pair/2,1.),state,1/spin


def tilted(ratio, index=0):
    """Unequal masses and inclined, generally eccentric orbits. No orbit fitting."""
    d = 1/ratio
    pair = 12*d**3
    a = (index+1)/9
    phase = 0.3+index*0.67
    tilt = 0.55+index*0.14
    c,s = cos(phase),sin(phase)
    p = (c*d/2,s*cos(tilt)*d/2,s*sin(tilt)*d/2)
    v = (0.94+0.02*index)*sqrt(12)*d/2
    return (pair*a,pair*(1-a),1.),(p,(1.,0.,0.),(-s*v,c*cos(tilt)*v,c*sin(tilt)*v),(0.,1.,0.)),0.5


def reference(m, initial, duration, steps=12, order=20, digits=60):
    """Taylor-expand the three absolute positions using ordinary pair forces.

    Retain the input doubles exactly when converting to decimal. Use a
    different frame from the tested code. No shared-field identity here.
    """
    with localcontext() as ctx:
        ctx.prec = digits
        a,b,c = map(D,m)
        mass = a,b,c
        p,r,v,w = ([D(x) for x in row] for row in initial)
        # Start the binary mass center at rest at the origin.
        def absolute(u, y):
            return [[-2*b*t/(a+b) for t in u], [2*a*t/(a+b) for t in u], y]

        x,velocity = absolute(p,r), absolute(v,w)
        h = D(duration)/steps
        for _ in range(steps):
            rows = [x,velocity]
            edges = {ij:([],[],[]) for ij in combinations(range(3),2)}
            for n in range(order-1):
                acc = [[D(0)]*3 for _ in range(3)]
                for (i,j),(dif,sq,inv) in edges.items():
                    dif.append([q-t for q,t in zip(rows[n][j],rows[n][i])])
                    sq.append(sum(sum(q*t for q,t in zip(dif[k],dif[n-k])) for k in range(n+1)))
                    # 2 S f' + 3 S' f = 0 for f = S^(-3/2).
                    if n:
                        inv.append(-sum((2*n+k)*sq[k]*inv[n-k] for k in range(1,n+1))/(2*n*sq[0]))
                    else:
                        inv.append(1/(sq[0]*sq[0].sqrt()))
                    for axis in range(3):
                        value = sum(inv[k]*dif[n-k][axis] for k in range(n+1))
                        acc[i][axis] += mass[j]*value
                        acc[j][axis] -= mass[i]*value
                rows.append([[value/((n+1)*(n+2)) for value in line] for line in acc])
            for i in range(3):
                for axis in range(3):
                    value, rate = rows[-1][i][axis], D(0)
                    for row in reversed(rows[:-1]):
                        rate, value = h*rate+value, h*value+row[i][axis]
                    x[i][axis],velocity[i][axis] = value,rate

        def relative(y):
            return (tuple(float((j-i)/2) for i,j in zip(y[0],y[1])),
                    tuple(float(k-(a*i+b*j)/(a+b)) for i,j,k in zip(*y)))
        return *relative(x), *relative(velocity)


def errors(case, expected, steps=STEPS):
    """Vector errors at the same instant. Normalize by the initial gap."""
    mass, initial, span = case
    return {method:dist(integrate(mass,initial,span,steps,method)[0],expected)/hypot(*initial[0])
            for method in METHODS}


def circular_errors(ratio, steps=STEPS):
    expected = (cos(1)/(2*ratio),sin(1)/(2*ratio),0.)
    return errors(orbit(ratio),expected,steps)


def snapshot_errors(ratio):
    """A sweep through 101 inclinations, compared to direct 60-digit arithmetic."""
    data = {key:[] for key in METHODS}
    for k in range(101):
        angle = k*0.031415926535897934
        p = (cos(angle)/(2*ratio),sin(angle)/(2*ratio),0.)
        z = (1.,0.,0.)
        with localcontext() as ctx:
            ctx.prec = 60
            def force(sign):
                y = [D(x)+sign*D(t) for x,t in zip(z,p)]
                q = sum(i*i for i in y)
                return [i/(q*q.sqrt()) for i in y]
            ref = [float((a-b)/2) for a,b in zip(force(1),force(-1))]
        for key in METHODS:
            data[key].append(dist(fields(p,z,key)[1],ref)/hypot(*ref))
    return {k:median(v) for k,v in data.items()}


def tilted_errors(ratio, count=8):
    rows = []
    for i in range(count):
        case = tilted(ratio,i)
        ref = reference(*case)
        check = reference(*case,steps=16,order=24,digits=72)
        if any(dist(x,y)>1e-16*hypot(*y) for x,y in zip(ref,check)):
            raise ArithmeticError("Cartesian reference needs refinement")
        rows.append(errors(case,check[0]))
    return rows


def table():
    print("Before floating-point rounding, shared series relative tail <=",float(truncation_bound()))
    print(f"RK4 steps: {STEPS}. Each integration uses {4*STEPS} acceleration calls.")
    print("ratio          "+"   ".join(f"{m:>10}" for m in METHODS))
    for label,experiment in (("median tide error, 101 directions",snapshot_errors),
                             ("one radian, rotating triple",circular_errors),
                             ("median tilted gap error, 8 launches per ratio",tilted_errors)):
        print(label)
        for ratio in RATIOS:
            rows = experiment(ratio)
            if isinstance(rows,dict):
                rows = [rows]
            print(f"{ratio:13d}  "+"   ".join(f"{median(e[m] for e in rows):10.3g}" for m in METHODS))


if __name__ == "__main__":
    table()
