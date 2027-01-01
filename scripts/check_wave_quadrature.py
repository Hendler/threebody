"""Optional floating-point cross-check of the three-body wave (NumPy).

Use the individual particle gradients, six ordered sectors of the triangle
and Gauss quadrature. This does not use the side operator, inverse moment
recurrence or half-domain formula to compute the numerical estimates.
"""

from itertools import permutations
from math import sqrt

import numpy as np

import triangle_wave as w


def points(degree, rate):
    # Use two compact coordinates per sector and integrate the scale
    # with a Laguerre weight. P is ordered from largest to smallest.
    a, b = np.polynomial.legendre.leggauss(degree)
    ss, ww = np.polynomial.laguerre.laggauss(15)
    t, r, h = np.meshgrid((a + 1) / 4, (a + 1) / 2, ss / rate, indexing="ij")
    W = b[:, None, None] * b[None, :, None] * ww[None, None, :] / (8 * rate)
    # Largest barycentric coordinate is 1-z; two smaller ones are z*t and z*(1-t).
    z = r / (2 - t)
    jac = z * h * h / (2 - t)
    P = [h * (1 - z), h * z * (1 - t), h * z * t]
    for i, j, k in permutations(range(3)):
        yield (P[i], P[j], P[k]), W * jac, i > j


def mat(p):
    n = 1 + max(max(k) for k in p)
    a = np.zeros((n, n, n))
    for k, v in p.items():
        a[k] = float(v)
    return a


def ev(p, x, y, z):
    sums = np.zeros_like(x)
    for i, j, k in np.argwhere(p != 0):
        sums += p[i, j, k] * x**i * y**j * z**k
    return sums


def norms(mode, degree):
    p = mat(mode.poly)
    # Combine derivatives in the three individual particle coordinates.
    d = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float) / 2

    def diff(f):
        out = np.zeros((3, *f.shape))
        for k in range(3):
            a = np.moveaxis(f, k, 0)
            b = np.moveaxis(out[k], k, 0)
            b[:-1] = a[1:] * np.arange(1, len(a))[:, None, None]
            out[k] -= float(mode.decay) * f
        return out

    dp = diff(p)
    d2p = np.array([diff(t) for t in dp])
    n = E = sigma = 0.0
    for (x, y, z), W, _ in points(degree, float(2 * mode.decay)):
        a, b, c = y + z, x + z, x + y
        f = ev(p, x, y, z)
        # Center C at origin, A on the horizontal axis, B in upper half plane.
        bx = (a * a + b * b - c * c) / (2 * b)
        by = np.sqrt(a * a - bx * bx)
        zero = np.zeros_like(x)
        coords = np.array([[b, zero, zero], [bx, by, zero], [zero, zero, zero]])
        edge = np.zeros((3, 3, 3, *x.shape))
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            edge[i, j] = (coords[j] - coords[k]) / (a, b, c)[i]
            edge[i, k] = -edge[i, j]
        grad = np.einsum("ki,ijv...->kjv...", d, edge)
        lap = np.einsum("ki,i...->k...", d, 4 / np.array([a, b, c]))
        out = np.zeros_like(x)
        for i in range(3):
            out += lap[i] * ev(dp[i], x, y, z)
            for j in range(3):
                out += np.sum(grad[i] * grad[j], axis=(0, 1)) * ev(d2p[i, j], x, y, z)
        H = -0.5 * out - (1 / a + 1 / b + 1 / c) * f
        n += np.sum(W * a * b * c * f * f)
        E += np.sum(W * a * b * c * f * H)
        sigma += np.sum(W * a * b * c * (H - f * float(mode.energy)) ** 2)
    return n, E / n, sqrt(sigma / n)


def main():
    u, v = w.load()
    ref = w.certify((u, v))
    for degree in (10, 16):
        m, e_u, su = norms(u, degree)
        n, e_v, sv = norms(v, degree)
        amp = 0.0
        for (x, y, z), weights, left in points(degree, float(u.decay + v.decay)):
            if left:
                amp += np.sum(
                    weights
                    * (y + z)
                    * (x + z)
                    * (x + y)
                    * ev(mat(u.poly), x, y, z)
                    * ev(mat(v.poly), x, y, z)
                )
        amp /= sqrt(m * n)
        print(
            f"Order {degree:2d}. Mean energies {e_u:.12f}, {e_v:.12f}. "
            f"Residuals {su:.12f}, {sv:.12f}. Overlap {amp:.12f}."
        )
    differences = (
        float(ref.norms[0]) / m - 1,
        float(ref.norms[1]) / n - 1,
        amp - ref.amplitude,
        su - sqrt(ref.variances[0]),
        sv - sqrt(ref.variances[1]),
    )
    if not all(abs(d) < 1e-10 for d in differences):
        raise ValueError(f"Cross-check disagrees with rational calculation {differences}")


if __name__ == "__main__":
    main()
