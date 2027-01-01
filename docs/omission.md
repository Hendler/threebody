# When can we leave out 21 gravitational pulls?

[Try the lunar comparison](https://hendler.github.io/threebody/#planets) · [Ten-body experiment](planets.md) · [Exact calculation](../scripts/omission.py) · [Lean algebra](../formal/Omission.lean) · [Lean data check](../formal/Enclosures.lean)

**Keep every pair touching the Sun, Earth or Moon.** Each added planet still moves and pulls on all three, and all three pull back. Only the interactions between those seven planets disappear. That leaves $3+3\times7=24$ of the $10\times9/2=45$ pairs. These are ordinary three-dimensional coordinates.

For each of 24 starts, the **entire first day** has a bound. Omitting these 21 pairs changes the computed Earth-to-Moon vector by **less than 4 micrometres** in the exact Newtonian point-mass model. The starts are the first of each month in 2024 at 00:00 TDB, from JPL DE440 and INPOP21a. We use the stored decimal states and the gravitational parameters of each solution.

This number bounds only the difference between two specified differential equations with identical initial conditions. It excludes integration error, uncertainty in the initial state, body shapes, relativity and tides. It cannot certify the actual Moon's position. The [laser experiment](planets.md) includes extra physics and longer intervals and gets its numbers by simulation.

## Why the effect is delayed

The omitted pulls change the added planets' accelerations at once. That moves them by order $t^2$. Only then does the force on the core change by order $t^2$. Two more integrations make the core position difference order $t^4$. A mathematically small time means a time short enough for the bounds below to hold.

This argument works with any number of added planets. The important condition is that every interaction touching a core body is retained. A missing direct pull on the Moon could change its position at order $t^2$.

## A bound without integrating an orbit

Let $\mu_i=Gm_i$ and $F(r)=r/|r|^3$. Each retained pair contributes $\mu_j F(x_j-x_i)$ to body $i$. Use km and seconds. Let $T$ be the time horizon and $h=T^2$. In both models enclose body $i$ in a ball of radius $R_i$ around its straight path $x_i(0)+t v_i(0)$.

**Step 1. Keep the bodies inside.** For each pair take the minimum distance of their straight paths at a common time in $[0,T]$, round down to the nearest kilometre, then subtract $R_i+R_j$. Call the result $d_{ij}$. Minimizing the squared distance is a quadratic calculation. With initial differences $r,v$, the minimizing time is $-r\cdot v/|v|^2$ clipped to the interval, or zero if $v=0$.

Check $d_{ij}>0$ and

$$
\frac{h}{2}\sum_{j\ne i}\frac{\mu_j}{d_{ij}^2}<R_i
\quad\text{for every } i.
$$

Up to any first exit the sum bounds that body's acceleration. Integrating it twice from the given state puts the body strictly inside its ball at the supposed exit, a contradiction. The positive separations also exclude collisions and permit continuation through $T$. This works for both systems and for every point interpolated between their positions at a common time.

**Step 2. Bound how much motion can change the pulls.** Use $C$ for the three core bodies and $P$ for the other planets. The derivative of $F$ has radial eigenvalue $-2/|r|^3$ and transverse eigenvalues $1/|r|^3$. Its norm along the interpolation is at most $2/d_{ij}^3$. Define

$$
L=\max_i\sum_{j\text{ retained with }i}\frac{4\mu_j}{d_{ij}^3},
\quad B=\max_{i\in P}\sum_{j\in P,\ j\ne i}\frac{\mu_j}{d_{ij}^2},
\quad E=\max_{i\in C}\sum_{j\in P}\frac{2\mu_j}{d_{ij}^3}.
$$

Let $U(t)$ be the largest position difference over all bodies, $V(t)$ the largest over core bodies. A retained link moves at most $2U$ between solutions. For an extra planet paired with the core we can improve that estimate to $U+V$. Hence the acceleration difference is at most $B+LU$ for any body, and at most $LV+EU$ for a core body. The small factor $E$ matters. It describes how strongly the distant planets can affect the core.

**Step 3. Integrate twice.** The initial differences in both position and velocity vanish. Put $M=\sup_{0<t\le T} U(t)/t^2$ and $N=\sup_{0<t\le T} V(t)/t^4$. Bounded accelerations give finite $M$. Substituting $V\le U\le Mt^2$ in the core acceleration estimate and integrating twice gives finite $N$ too.

The integral of $(t-s)s^k$ from zero to $t$ is $t^{k+2}/((k+1)(k+2))$. Substituting both bounds into the acceleration estimates gives

$$
12M\le6B+LhM,\qquad 60N\le5EM+2LhN.
$$

For $Lh<12$, eliminating $M,N$ bounds any relative position error $D$ within the core throughout the interval,

$$
D\le 2Nh^2 \le \frac{30EBh^2}{(12-Lh)(30-Lh)}.
$$

[`shortArc`](../formal/Omission.lean) checks this algebra in division-free form. The calculus and interpretation of the hypotheses are given above. The bound applies from a common start. Adding up daily bounds would ignore the errors passed from one day to the next.

## The 24 checks

Use $T=86{,}400$ seconds, radii of 30,000 km for Earth, 50,000 km for the Moon and 500,000 km for every other body. These enclosures are deliberately generous. Both [Python](../scripts/omission.py) and the executable [Lean check](../formal/Enclosures.lean) parse the [starting states](../examples/lunar-states.json) as exact decimals and use integer upper bounds on the two sets of $\mu_i$. The body's enclosure, gravity bound and units are separate from its physical radius.

| Common upper limit | Value |
| --- | ---: |
| $L$ | $7\times10^{-11}$ s⁻² |
| $B$ | $5\times10^{-10}$ km/s² |
| $E$ | $1.6\times10^{-18}$ s⁻² |
| $LT^2$ | $0.5225472$ |

Substitution gives a common limit below $3.954$ µm. Taking the constants separately for each start gives a largest upper bound below $3.515$ µm. Both numbers are upper bounds. Neither estimates the actual error by subtracting two nearly equal floating-point outputs.

~~~sh
python3 -B scripts/omission.py
just proof
~~~

## The fourth power can occur

Write $\Delta$ for full minus reduced and $r=x_M-x_E$. For an added planet $p$ define $H_p=DF(x_p-x_M)-DF(x_p-x_E)$ at launch. In a collision-free Newtonian system,

$$
\Delta r(t)=\frac{t^4}{24}\sum_{p<q,\ p,q\in P}
 \mu_p\mu_q(H_p-H_q)F(x_q-x_p)+O(t^5).
$$

Differentiate the retained accelerations twice. Positions, velocities and core accelerations initially match. Terms quadratic in velocities therefore cancel, leaving the force derivative times the acceleration changes at the two ends of each omitted pair. Their signs are opposite. [`pairContribution`](../formal/Omission.lean) checks the componentwise collection of these terms.

For five unit masses initially at rest on a line at $0,1,-5,3,5$ with $G=1$, choose the first three as the core and measure the second relative to the first. The derivative in one dimension is $-2/|x|^3$. Removing the link between 3 and 5 gives the coefficient $-17353/10368000\ne0$ of $t^4$. The [test](../scripts/test_pair_planets.py) checks its sign and magnitude on two short steps. This shows that the exponent is attainable. We make no claim that the finite-time constant is sharp or that the reduction is new.
