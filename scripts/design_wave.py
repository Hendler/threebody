"""Recreate the two fixed trial waves in examples/triangle-wave.json.

One inverse iteration per symmetry, using only Python's standard library.
The decimal solve proposes coefficients. triangle_wave.py checks the
rounded states from scratch, without trusting the solve or the search.
"""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import cache
from math import lcm

import triangle_wave as w


def solve(matrix, rhs):
    """Eliminate with partial pivoting at a fixed decimal precision."""
    with localcontext() as ctx:
        ctx.prec = 64
        a = [list(map(Decimal, row + [b])) for row, b in zip(matrix, rhs, strict=True)]
        n = len(a)
        for i in range(n):
            k = max(range(i, n), key=lambda j: abs(a[j][i]))
            a[i], a[k] = a[k], a[i]
            pivot = a[i][i]
            a[i] = [x/pivot for x in a[i]]
            for j in range(n):
                if i != j:
                    scale = a[j][i]
                    a[j] = [x-scale*y for x, y in zip(a[j], a[i], strict=True)]
        return [round(10**12*row[-1]/abs(a[0][-1])) for row in a]


def clear_denominators(values):
    den = lcm(*(v.denominator for v in values))
    return [v.numerator*(den//v.denominator) for v in values]


def mode(odd, degree, decay, energy):
    keys = [(i, j, n-i-j) for n in range(degree+1)
            for j in range(n+1) for i in range(min(j, n-j)+1)
            if (i < j if odd else j <= n-i-j)]
    polys = [w.basis(key, odd) for key in keys]
    errors = [w.residual(w.Mode(decay, energy, p)) for p in polys]

    # K_ij = <(H-E) phi_i, (H-E) phi_j>. Scale the sparse coefficients
    # and moment table by common denominators before their inner products.
    den = lcm(*(v.denominator for r in errors for v in r.values()))
    rows = [[(*k, int(den*v)) for k, v in r.items()] for r in errors]
    all_keys = set().union(*errors)
    powers = {tuple(sorted((i+x, j+y, k+z))) for i,j,k in all_keys
              for x,y,z in all_keys}
    ordered = sorted(powers)
    moments = clear_denominators([w.inverse_integral(w.Poly({key:1}), 2*decay)[0]
                                  for key in ordered])
    lookup = dict(zip(ordered, moments, strict=True))

    @cache
    def get(i, j, k):
        return lookup[tuple(sorted((i, j, k)))]

    n = len(keys)
    matrix = [[0]*n for _ in range(n)]
    for a, left in enumerate(rows):
        for b, right in enumerate(rows[:a+1]):
            value = sum(u*v*get(i+x, j+y, k+z) for i,j,k,u in left for x,y,z,v in right)
            matrix[a][b] = matrix[b][a] = value
    # The first seed is 1 or y-x. The positive half-space fixes the sign.
    rhs = clear_denominators([w.integral(w.WEIGHT*polys[0]*p, 2*decay) for p in polys])
    coeff = solve(matrix, rhs)
    test = sum((p*c for p,c in zip(polys,coeff,strict=True)), w.Poly())
    sign = 1 if w.integral(w.WEIGHT*test, 2*decay, half=True) > 0 else -1
    return [(i, j, k, sign*c) for (i,j,k),c in zip(keys, coeff, strict=True)]


def render():
    chunks = []
    for name, degree, decay, energy in [("even", 8, F(8, 5), F(-5359, 5000)),
                                        ("odd", 7, F(2, 3), F(-283, 625))]:
        terms = mode(name == "odd", degree, decay, energy)
        body = ",\n".join(f"      [{i}, {j}, {k}, {c}]" for i,j,k,c in terms)
        chunks.append(f'  "{name}": {{\n    "decay": "{decay}", "energy": "{energy}",\n'
                      f'    "terms": [\n{body}\n    ]\n  }}')
    return "{\n" + ",\n".join(chunks) + "\n}\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the committed coefficients")
    args = parser.parse_args()
    text = render()
    if args.check:
        if text != w.STATES.read_text():
            parser.error("the stored waves differ from this design")
        print("Both coefficient lists match.")
    else:
        print(text, end="")
