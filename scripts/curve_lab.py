"""Independent reference positions and baseline errors for the public experiment."""

from functools import lru_cache
from math import dist, isclose, pi, sqrt
from pathlib import Path
import argparse
import json
import fitted_orbit as fit
import gap
import gap_benchmark
import kepler_comparison
import spin_step
import triangle as tr

BASELINES = Path(__file__).resolve().parents[1] / "examples" / "orbit-errors.json"
ECCENTRICITIES = (0., .0001, .001, .3)
GRIDS = (32,64,128,256)
# Scale the dimensionless outer length to one million km.
METRES = 1_000_000_000


def oracle(case, steps=48, *, all_edges=False):
    """Compute moon relative to planet with 60-digit Cartesian Taylor steps."""
    a,b,c = case['m']
    values = []
    for key in ('x','v'):
        x,y,z = case[key]
        values.extend(gap.from_cartesian((b,c,a), (y,z,x))[:2])
    p,r,_,_ = gap_benchmark.reference((b,c,a),values,case['duration'],steps,24,60)
    if all_edges:
        x,y,z = gap.cartesian((b,c,a),p,r)
        return tr.close(tr.two([z,x,y]))
    return tr.scale(p,2)


@lru_cache(maxsize=4)
def experiment(eccentricity):
    case = fit.satellite(eccentricity=eccentricity)
    start = tr.State.from_model(tr.model_for(case))
    ref = oracle(case)
    baseline = {}
    for n in GRIDS:
        baseline[n] = {"kepler":kepler_comparison.miss(eccentricity,n,ref)}
        for method in ('hermite','sixth'):
            end = fit.integrate(start, case['duration'], n, method)
            baseline[n][method] = METRES*dist(end.edges[0],ref)
    return dict(m=case['m'], duration=case['duration'], x=start.edges, v=start.rates,
                ref=ref, baseline=baseline, metres=METRES)


NUDGES = (.001,.002,.005,.01,.1)
SIDE = 1_000_000  # 1000 km, expressed in metres


def triangle_case(nudge):
    """Spin a unit triangle and add transverse speed to A only."""
    w = sqrt(3)
    return dict(m=[1.,1.,1.], x=[(.5,sqrt(3)/2,0.),(0.,0.,0.),(1.,0.,0.)],
                v=[(-w*sqrt(3)/2,w*.5,w*nudge),(0.,0.,0.),(0.,w,0.)],duration=2*pi/w)


def worst(edges, ref):
    return SIDE*max(dist(x,y) for x,y in zip(edges,ref,strict=True))


@lru_cache(maxsize=len(NUDGES))
def formation(nudge):
    case = triangle_case(nudge)
    start = tr.State.from_model(tr.model_for(case))
    ref = oracle(case,all_edges=True)
    baseline = {}
    for n in GRIDS:
        baseline[n] = {"kepler":worst(kepler_comparison.propagate(case,n,all_edges=True),ref)}
        for method in ("hermite","sixth"):
            end = fit.integrate(start,case['duration'],n,method)
            baseline[n][method] = worst(tr.close(end.edges),ref)
    return dict(m=case['m'], duration=case['duration'], x=start.edges, v=start.rates,
                ref=ref, baseline=baseline, metres=SIDE)


def spin_error(case, data, n, *, moon=False, ratio=1.):
    start = tr.State.from_model(tr.model_for(case))
    # The frequency is given by the initial orbit geometry, before any integration.
    w = sqrt((start.m[1]+start.m[2])/.001**3) if moon else sqrt(sum(start.m))
    end = spin_step.integrate(start, case["duration"], n, w*ratio)
    if moon:
        return METRES*dist(end.edges[0],data['ref'])
    return worst(tr.close(end.edges),data['ref'])


def triangle_results(nudge,n):
    data = formation(nudge)
    case = triangle_case(nudge)
    fitted = fit.integrate(tr.State.from_model(tr.model_for(case)),case['duration'],n)
    return {**data['baseline'][n], 'fitted':worst(tr.close(fitted.edges),data['ref']),
            'spin':spin_error(case,data,n)}


def configuration():
    return dict(triangle=[formation(d) for d in NUDGES],moon=[experiment(e) for e in ECCENTRICITIES])


def comparison_rows(trials):
    return {kind: [trial["baseline"] for trial in group] for kind,group in trials.items()}


def published_configuration():
    """Preserve byte-identical HTML across libm implementations.

    Keep initial conditions and the Cartesian references fresh. Recompute all
    comparison errors, but serialize the recorded run after verifying agreement.
    """
    trials = configuration()
    recorded = json.loads(BASELINES.read_text(encoding="utf-8"))
    if recorded.keys() != trials.keys():
        raise ValueError("comparison systems changed")
    for kind, group in trials.items():
        for trial, saved in zip(group, recorded[kind], strict=True):
            if set(saved) != set(map(str, GRIDS)):
                raise ValueError("comparison grids changed")
            for n, row in trial["baseline"].items():
                values = saved[str(n)]
                if row.keys() != values.keys():
                    raise ValueError("comparison methods changed")
                for method, error in row.items():
                    # Metres. The finest split errors approach the rounding
                    # floor. A relative tolerance alone is misleading there.
                    if values[method] < 0 or not isclose(error, values[method], rel_tol=1e-6, abs_tol=1e-7):
                        raise ArithmeticError(
                            f"{kind}, {n} steps, {method}: {error} m vs saved {values[method]} m")
    return {kind: [dict(trial, baseline=row) for trial, row in zip(group, recorded[kind], strict=True)]
            for kind, group in trials.items()}


def results(e, n):
    case = fit.satellite(eccentricity=e)
    start = tr.State.from_model(tr.model_for(case))
    data = experiment(e)
    fitted = fit.integrate(start,case['duration'],n)
    return {**data['baseline'][n], 'fitted': METRES*dist(fitted.edges[0],data['ref']),
            'spin':spin_error(case,data,n,moon=True)}


def verify():
    for e in ECCENTRICITIES:
        case = fit.satellite(eccentricity=e)
        discrepancy = METRES*dist(oracle(case,64),experiment(e)['ref'])
        if discrepancy > 1e-7:
            raise ArithmeticError(f"unresolved Cartesian reference at e={e}")
    row = results(0.,64)
    if not (.001 < row['fitted'] < .0011 and 350 < row['sixth']/row['fitted'] < 375):
        raise ArithmeticError("near-circle result changed")
    loss = results(.001,64)
    if loss['sixth'] >= loss['fitted']:
        raise ArithmeticError("recheck crossover example")
    for d in NUDGES:
        data = formation(d)
        if worst(oracle(triangle_case(d),64,all_edges=True),data['ref']) > 1e-7:
            raise ArithmeticError("unresolved triangle reference")
    return row, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-comparisons", action="store_true",
                        help="record the comparison run used by the offline lab")
    args = parser.parse_args()
    verify()
    if args.save_comparisons:
        rows = comparison_rows(configuration())
        BASELINES.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
    print("Largest relative-position miss in metres for the spinning triangle")
    print("   push    steps        SABA3          Hermite 4      Hermite 6      fitted           spin")
    for d in NUDGES:
        for n in GRIDS:
            print(f"{d:7g}   {n:5d}", *(f"{x:14.6g}" for x in triangle_results(d,n).values()))
    print("Final relative-position errors in metres at a 1000 km semimajor axis")
    print("   e       steps        SABA3          Hermite 4      Hermite 6      fitted           spin")
    for e in ECCENTRICITIES:
        for n in GRIDS:
            print(f"{e:7g}   {n:5d}", *(f"{x:14.6g}" for x in results(e,n).values()))
