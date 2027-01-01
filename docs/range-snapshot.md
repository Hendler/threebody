# Recover missing distances from four moving points

Pick four bodies that form a tetrahedron at the measurement instant. Measure all six links among them and the four links from each other body to them. This takes **$4N-10$ links**, each with three simultaneous readings of squared distance $s$, its rate $s'$ and its second derivative $s''$.

These readings determine the same three quantities for **every pair**. The bodies can follow any twice-differentiable paths in 3D, even under external forces. The calculation recovers a single snapshot. Predicting motion from it requires a dynamical model and can leave [two possible futures under Newtonian gravity](pair-motion.md).

## Try six points

Run the [Python demo](../scripts/range_snapshot.py) from the repository root with Python 3.11 or later.

```sh
python3 scripts/range_snapshot.py
```

Four anchors sit at the origin and the unit axes. The two remaining points start one unit apart and approach at two units per unit time. From 14 links the program reconstructs their missing triple $(1,-4,8)$, as expected from $s(t)=(1-2t)^2$.

To use your own data, call `complete_snapshot(n, links)` with a dictionary mapping each pair `(i, j)` to `(s, ds, d2s)`. Number the anchors 0 through 3. Supply exactly the pairs with `0 <= i < j < n` and `i < 4`. The returned dictionary contains all $N(N-1)/2$ pairs.

## Why it works

Write $r_i=x_i-x_0$ and form the moving basis $R=[r_1\ r_2\ r_3]$. The cosine rule $r_i\cdot r_j=(s_{0i}+s_{0j}-s_{ij})/2$ gives the anchor Gram matrix $G=R^\top R$ and each $g_i=R^\top r_i$ from the measured links. The same linear formula gives both derivatives.

Solve for coordinates $c_i$ in this basis using the product rule.

$$
G c_i=g_i,\qquad
G c_i'=g_i'-G'c_i,\qquad
G c_i''=g_i''-G''c_i-2G'c_i'.
$$

Now $s_{ij}=(g_i-g_j)^\top(c_i-c_j)$. Differentiate twice for the remaining readings. The basis factorization is reused across bodies. Writing all pairs takes quadratic time and space.

## Numerical limits

Use separated bodies, consistent readings and well-scaled units. Nearly coplanar anchors can amplify roundoff, especially in the second derivative. The demo rejects nonpositive pivots and anchor Gram matrices with infinity-norm condition number above $10^6$. It checks $g_i^\top c_i=s_{0i}$ and both derivatives within $10^{-9}$ times the largest absolute reading of the same order among the six anchor links and that body's four links. These checks can reject valid but poorly conditioned inputs. Try a better-spaced tetrahedron. The method assumes exact data and supplies no error bounds for noisy sensors.
