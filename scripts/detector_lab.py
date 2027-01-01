"""Synthetic observations. Run with python3 -B scripts/detector_lab.py."""

from math import dist, sqrt

from detector import Unresolved, differences, locate, solve_planes
from triangle import add, sub, scale, norm, dot, cross
import forced_motion as fm

POINTS = ((0.,1/sqrt(3),0.),(-.5,-.5/sqrt(3),0.),(.5,-.5/sqrt(3),0.))
SOURCES = {"offset": (.75,-.25,1.6), "near": (.01,-.003,1.6),
           "tie": (0.,.6,1.6), "axis": (0.,0.,1.6), "none": None}
MU = .4
KICK = .01
DIRECTIONS = ((1.,0.,0.), (0.,1.,0.), (0.,0.,-1.))


def model(mode="offset", kick=0.):
    bodies = tuple(fm.Body(1/3,p,(-p[1],p[0],kick if i==0 else 0.))
                   for i,p in enumerate(POINTS))
    source = SOURCES[mode]
    if source is not None:
        bodies += (fm.Body(MU,source,(-.12,.07,-.08)),)
    return fm.Model(bodies)


def readings(system):
    """Simulate total accelerations, then subtract the known internal field."""
    p,v = zip(*((b.pos,b.vel) for b in system.bodies))
    outer = fm.accelerations(system,p,v)
    inner = fm.accelerations(fm.Model(system.bodies[:3]),p[:3],v[:3])
    return tuple(sub(x,y) for x,y in zip(outer[:3],inner))


def jerk_ab(system):
    """Analytic A-minus-B force derivative, including the mutual pulls."""
    def jerk(i):
        body = system.bodies[i]
        value = fm.ZERO
        for j,other in enumerate(system.bodies):
            if j==i:
                continue
            r,v = sub(other.pos,body.pos),sub(other.vel,body.vel)
            value = add(value,scale(sub(v,scale(r,3*dot(r,v)/dot(r,r))),other.mass/norm(r)**3))
        return value
    return sub(jerk(0),jerk(1))


def jump(mode):
    def residual(speed):
        all_four = model(mode,speed)
        return sub(jerk_ab(all_four),jerk_ab(fm.Model(all_four.bodies[:3])))
    return scale(sub(residual(KICK),residual(0)),1/KICK)


def scenario(mode, noise=0., pulse=False):
    raw = readings(model(mode))
    trial = tuple(add(a,scale(d,noise/2)) for a,d in zip(raw,DIRECTIONS))
    return locate(POINTS,trial,noise=noise,jump=jump(mode) if pulse else None)


def from_tracks(dt, steps=4, perturbation=0.):
    """Only three visible positions at t = -dt, 0, +dt enter the estimate.

    Each observer's position at +dt has a fixed perturbation of the indicated
    norm. The zero-time positions and masses are assumed exact.
    """
    system = model()
    minus = fm.simulate_state(system,dt,steps,backward=True)[0][:3]
    plus = fm.simulate_state(system,dt,steps)[0][:3]
    measured = tuple(scale(add(sub(m,p),add(sub(q,p),scale(d,perturbation))),1/dt**2)
                     for m,p,q,d in zip(minus,POINTS,plus,DIRECTIONS))
    self_g = fm.accelerations(fm.Model(system.bodies[:3]),POINTS,(fm.ZERO,)*3)
    # Finite differences supply approximate planes, not exact accelerations.
    # Report their raw intersection without claiming a mass or a noise bound.
    edges = differences(POINTS)
    fields = differences(tuple(map(sub,measured,self_g)))
    return solve_planes(POINTS,edges,tuple(map(cross,edges,fields)),0.)[0]


def verify():
    offset = scenario("offset",1e-5)
    near = scenario("near",1e-5)
    for result,mode in ((offset,"offset"),(near,"near")):
        if not 0 < dist(result.position,SOURCES[mode]) <= result.bound:
            raise ArithmeticError("recheck noise bound")
    for mode in ("offset","tie","axis"):
        fit = scenario(mode,pulse=mode=="axis")
        if dist(fit.position,SOURCES[mode]) > 1e-8 or abs(fit.mu-MU)>1e-8:
            raise ArithmeticError("recheck exact recovery")
    return offset, near


if __name__ == "__main__":
    verify()
    print("Geometry, pair error budget, method, position error, Gm estimate, location bound")
    for mode in SOURCES:
        for noise in ([0.,1e-7,1e-5] if mode in ("offset","near") else [0.]):
            try:
                fit = scenario(mode,noise)
            except Unresolved as exc:
                print(mode,exc)
                if mode!="axis":
                    continue
                fit = scenario(mode,pulse=True)
            print(mode,noise,fit.method,dist(fit.position,SOURCES[mode]),fit.mu,fit.bound)
    print("Four-body trajectories, sample spacing, position error (noiseless, one disturbed frame)")
    for dt in (.02,.01,.005,.0025,.00125,.000625):
        print(dt, *(dist(from_tracks(dt,perturbation=p),SOURCES["offset"]) for p in (0.,1e-10)))
