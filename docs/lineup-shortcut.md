# Predict a near miss with a square

[One-time checker and predictor](../scripts/lineup_shortcut.py) · [Regression tests](../scripts/test_pair_shortcut.py) · [Collision proof](lineup-certificate.md) · [Numerical solver](../scripts/first_lineup.py)

**How far apart are A and B when the three bodies first form a straight line?** For a particular family of very close calls, subtract one number, square the difference and multiply by one of two constants. Each new prediction needs zero force evaluations.

Start from rest under Newtonian gravity with $G=1$. Put masses $(4,1,1)$ at $A=(1/2,0)$, $B=(-1/2,0)$ and $C=(x,6/5)$. The unit of length is the initial distance between A and B. Use this rule only for $0.03353879\le x\le0.03355879$.

$$
x_0=0.033548790582565716142809415,\qquad d=x-x_0.
$$

| Miss | First middle body | Predicted AB gap |
| --- | --- | --- |
| $d<-2\times10^{-26}$ | B | $0.04584011482\,d^2$ |
| $d>2\times10^{-26}$ | A | $0.02981752166\,d^2$ |

**For $|d|\ge10^{-17}$ the relative error is below 0.1% across the whole window.** In the original narrow bracket $0.03354879058\le x\le0.03354879059$, the same miss threshold gives an error below $10^{-8}$, less than one part in 100 million. The wider window covers two million times the width of that bracket. The same two constants work throughout.

There is exactly one first-lineup collision in the wider window. The actual collision offset $x_*$ lies within $2\times10^{-26}$ of $x_0$. Inside this smaller uncertainty interval the code returns bounds and leaves the middle body undecided. Between the two thresholds it returns the side and explicit bounds with weaker relative accuracy.

For example, moving C exactly $10^{-12}$ left of $x_0$ gives a predicted gap of $4.584011482\times10^{-26}$, with B in the middle. Halving the miss quarters the predicted gap. The distance is taken at the **first lineup**, which can differ from closest approach.

This is a local result for ideal mathematical points with exactly specified inputs. Physical size, uncertain measurement and additional forces can dominate such a tiny distance. The formula does not generate a full orbit. All setup work is specific to these masses, height and initial conditions. The broader method below applies to other transverse binary encounters given suitable regularization and fresh bounds.

## Reproduce the comparison

Run from the project root with Python 3.11 or newer.

```sh
python3 -B scripts/lineup_shortcut.py --verify
python3 -B scripts/lineup_shortcut.py --offset 0.033548790581565716142809415
python3 -B scripts/lineup_shortcut.py --offset 0.03354
python3 -B scripts/lineup_shortcut.py --timing
```

The predictor uses exact rational arithmetic and the printed constants. Supply original decimal strings when exact decimal launches matter. Subtracting two rounded floating-point numbers close to $0.03355$ can lose almost the entire miss. An input float is treated as the exact binary number supplied. Printed bounds are rounded for display. The Python function `predict` returns the exact rational endpoints.

The comparison uses the existing regularized fourth-order Runge–Kutta solver, including its event bisection. Both methods receive the **same binary64** number nearest to each target $x_0+j\times10^{-12}$. The RK solver works in ordinary double precision throughout, including its representation of the height. It identifies the middle body from the direction of the inner pair relative to C. This avoids subtracting almost equal long sides. A general orbit solver also returns other quantities, including the time of lineup.

The table gives conservative lower bounds on the observed RK relative gap error in one run. For example, 0.09 means at least 9%. Each bound comes from the entire certified gap interval $[L,U]$, using $\max(0,1-r/L,r/U-1)$ for a computed nonnegative gap $r$. The formulas and inputs give the reference interval without treating the scalar estimate as exact.

| Target $j$ | Middle body | RK step $1/128$ | $1/512$ | $1/2048$ | Formula error ceiling |
|---|---|---:|---:|---:|---:|
| $-2$ | B | 18 | 0.048 | 0.00015 | $10^{-8}$ |
| $-1$ | B | 93 | 0.095 | 0.000075 | $10^{-8}$ |
| $1$ | A | 196 | 0.099 | 0.00031 | $10^{-8}$ |
| $2$ | A | 55 | 0.049 | 0.00039 | $10^{-8}$ |

The default RK step put A in the middle on both negative misses. Both finer resolutions identified the right middle body throughout these four trials. Results can vary with rounding. The comparison establishes a gain for this observable and solver, leaving higher-precision and other event algorithms open.

**Cost matters.** One serial Python 3.14 run took 5.74 seconds to verify the stored constants. The check uses 125 steps and two restricted evaluations of the order-seven interval system with first variations for each of the two windows. Both windows share 63 order-23 steps for one reference trajectory. This excludes the exploratory search for the constants. Once available, exact queries including interval bounds took about 20 microseconds each averaged over 4,000 calls. The RK solver took about 2.25, 6.42 and 27.2 milliseconds per query at the three resolutions, averaged over 12 calls each. The corresponding numbers of right-hand-side evaluations were 680, 2,168 and 8,132. At these timings a fresh verification costs roughly as much as 210 of the finest RK queries. This is most useful for repeated queries or as a solver test. A single RK trajectory costs much less than a fresh certificate.

## Why the two constants differ

Use the [regularized equations and event rays](lineup-certificate.md#why-the-separation-is-quadratic). Write $A-B=w^2$, $p=dw/ds$, $y=C-(4A+B)/5$, and identify $w$ with the two-component real vector $W$. At the collision, let $D_*$ be the determinant of the Jacobian $\partial W/\partial(s,x)$. The direction of the incoming pair tends to $p_*^2/|p_*|^2$ because $w=p_*(s-s_*)+O((s-s_*)^2)$. Let $\theta$ be the angle between this limiting direction and $y_*$. Let $M$ be the gravitational parameter of the pair, here 5.

The limiting coefficients $C_A,C_B$ of $AB(T)/(x-x_*)^2$ on the branches with A and B in the middle satisfy

$$
 C_A=\frac{4D_*^2}{M(1-\cos\theta)},\qquad
 C_B=\frac{4D_*^2}{M(1+\cos\theta)},\qquad
 \frac{C_A-C_B}{C_A+C_B}=\cos\theta.
$$

Thus the relative imbalance of the two gap coefficients measures the incoming angle. Here it gives $\cos\theta\approx-0.212$. To see the identity, let $e$ be the unit regularized event ray for A. Squaring it gives $y_*/|y_*|$. The squared determinant $\det(p_*,e)^2=|p_*|^2(1-\cos\theta)/2$ follows by the double-angle formula. The B ray is perpendicular to the A ray and gives the plus sign. Now use $2|p_*|^2=M$ and the segment determinant formula. The calculation requires a transverse collision with nonzero ray determinants. It explains the limiting coefficients. The finite error bounds below use the entire event region.

## How to certify the formula

The [checker](../scripts/lineup_shortcut.py) uses the outward-rounded integer operations of [certify_lineup.py](../scripts/certify_lineup.py). Write $s_0=0.970458606928991039831585946$. The following proof checks the proposed constants directly for each window separately. No assumption about a numerical root finder is required.

1. **Trap all event times.** As in the [first proof](lineup-certificate.md#one-time-interval-for-every-offset), both event factors are positive before the final time slab $[124/128,125/128]$, have derivatives below $-1$ there and end negative. Thus each has one continuous zero time as a function of launch offset. At $s_0$ both factors have absolute value below $\epsilon=2^{-128}\lfloor 2^{128}/10^k\rfloor$ with $k=4$ for the wider window and $k=10$ for the original bracket. Hence both zero times lie in $[s_0-\epsilon,s_0+\epsilon]$. The checker evaluates the Taylor enclosure with an interval of end times to bound the state and Jacobian throughout this smaller rectangle.
2. **Locate the root using one residual.** Set $P=(s_0,x_0)$ and enclose $W(P)=(a,b)$ with an order-23 calculation. For any first event $Q=(s,x)$ use the segment-average Jacobian between $P$ and $Q$. Write $(p,q)$ for its first column and $D$ for its determinant. The segment lies in the smaller rectangle. Therefore $D<0$, and
   $\det((p,q),W(Q))=D(x-x_0-\eta)$ with $\eta=(qa-pb)/D$.
   The interval residual and Jacobian bounds give $|\eta|<E=2\times10^{-26}$ for **every** such segment. The left endpoint must lie on the B ray, whose determinant is positive, and the right on the A ray, whose determinant is negative. The factor zero times therefore exchange order. By continuity they agree somewhere, giving a collision. Every segment-average Jacobian is invertible, proving uniqueness. At the collision $W(Q)=0$, so $|x_*-x_0|<E$.
3. **Bound every gap.** Use the segment from the true collision to any regular first event. Its Jacobian belongs to the same interval box. The [ray determinant calculation](lineup-certificate.md#why-the-separation-is-quadratic) bounds $AB(T)/(x-x_*)^2$ between $c(1-\tau)$ and $c(1+\tau)$ with $\tau=7\times10^{-4}$ for the wider window and $\tau=4\times10^{-9}$ for the original bracket. Here $c$ is the corresponding printed coefficient. For $|d|>E$, this gives the exact rational bounds

$$
 L=c(1-\tau)(|d|-E)^2,\qquad U=c(1+\tau)(|d|+E)^2.
$$

For $|d|\le E$ take $L=0$ and use the larger coefficient for $U$. Finally, at $|d|\ge10^{-17}$, put $e=E/|d|\le2\times10^{-9}$. The ratio of the true gap to the prediction lies between $(1-\tau)(1-e)^2$ and $(1+\tau)(1+e)^2$. Taking reciprocals bounds the relative prediction error by $10^{-3}$ throughout the wider window and $10^{-8}$ in the original bracket, as checked by [exact arithmetic](../scripts/test_pair_shortcut.py).

These are computer-assisted bounds for Newtonian point masses. The interval arithmetic and analysis are independent of the browser display and are outside the [Lean proof scope](../formal/README.md).
