# Can the triangle tell us the masses?

[Try the experiment](https://hendler.github.io/threebody/#weigh) · [Estimator](../scripts/weigh_triangle.py) · [Lean](../formal/Mass.lean) · [Tests](../scripts/test_pair_weigh.py)

Try **Simulate an accelerating camera**. The paths bend differently, so the mass estimates from the paths change. The sides stay the same. Then switch to the **equilateral orbit**. Now the sides give the total mass, but they no longer reveal how it is divided.

Choose **Tumbling triangle**, expand **Starting positions, velocities and masses** and download the current run. In the repository, pass the CSV to the estimator. The example below uses the default download name.

~~~sh
python3 -B scripts/weigh_triangle.py ~/Downloads/threebody-orbit.csv
~~~

With no argument the script regenerates the same experiment locally. It reads time and the nine position coordinates. It ignores every mass and velocity column. Using only the first three frames for estimation gives

| Body | Input mass | Estimate |
|---|---:|---:|
| A | 1 | 0.9999815 |
| B | 1.25 | 1.2499526 |
| C | 0.75 | 0.7500216 |

The program infers the velocities too. Starting from that estimate it predicts the next 538 frames. The maximum over all bodies and held-out times of the Euclidean position error is about 0.000291 model units. This is a synthetic, noiseless test. The [Moon comparison](moon.md) is a separate forward prediction with known gravitational parameters.

The browser also scores the largest absolute error in any of the three side lengths. It estimates the masses from the sides, obtains velocities by centered differences and takes one Verlet step per saved frame. Only the first three frames enter the estimate. Scoring begins at frame four. With the accelerating camera the positions move away from the predicted paths by as much as 2.017522 model units. The largest side-length error stays at 0.000163 in both runs. The camera offset cancels from both ends of every side. The raw orbit CSV uses the original frame.

No forecast score is displayed when the individual masses are unresolved, there are no later frames, or a close encounter makes these coarse steps unreliable. The browser guard stops if the fastest relative speed times the sample interval exceeds one tenth of the shortest side, or the total mass times the squared interval exceeds one hundredth of its cube. It is a resolution check, separate from the mass uncertainty bound below.

## What is the camera doing?

Changing the viewing angle in the animation never changes the recorded coordinates. In the [three-frame experiment](../web/triangle.js) the checkbox deliberately subtracts $(0.025t^2,0,0)$ from each measured position. This observer accelerates along $x$ at $0.05$ in model units. Each path picks up the same apparent acceleration. The directed sides cancel it.

If the original frame is inertial, the individual paths contain extra information. At A the acceleration is $a_A=m_B f_C-m_C f_B$, where $f_C$ points from A to B and $f_B$ from C to A. Here $f_i=e_i/|e_i|^3$ and $G=1$. Crossing both sides with either pull direction eliminates one mass. Cycle the labels to get all three. This works even at an equilateral triangle. For each $i$ with cyclic partners $j,k$, the browser combines both equations for $m_i$ by fitting the same coefficient to

$$
 f_i\times a_j=m_i(f_k\times f_i),\qquad
 f_i\times a_k=m_i(f_i\times f_j).
$$

This explains the **Paths** column. The **Sides** column and the Python estimator below only require relative acceleration for mass estimation. Both approaches use calibrated 3D positions in nonrotating axes. Recovering 3D positions from flat photographs is a different problem.

## Why acceleration can reveal mass

Keep the [two-arrow notation](turning-plane.md). Stack the measured components over all available times. Write $F_i$ for the stack of $e_i/|e_i|^3$, $A_i$ for the stack of $\ddot e_i$, $s=F_A+F_B+F_C$, and absorb $G$ into the masses. The entire force law is

$$
A_i=m_i s - M F_i,\qquad M=m_A+m_B+m_C .
$$

**One exact measurement of the three arrows and their accelerations determines all three masses whenever the bodies form a triangle that is neither straight nor equilateral.** It works for an isosceles triangle too. The observer needs labelled vectors with known distance and time scales in axes that do not rotate. Common translation or acceleration cancels. Separate external accelerations must be known and subtracted.

Geometrically, the part of each $A_i$ perpendicular to $s$ tells you the total mass. What remains along $s$ tells you the individual mass. Put

$$
\beta_i=\frac{F_i\cdot s}{s\cdot s},\quad P_i=F_i-\beta_i s,\quad
M=-\frac{\sum_i P_i\cdot A_i}{\sum_i |P_i|^2},\qquad
m_i=\beta_i M+\frac{A_i\cdot s}{s\cdot s}.
$$

Projecting the force law gives these formulas directly. They are also the unconstrained least-squares solution for acceleration errors with the geometry held fixed, since $\sum A_i=0$ and $\sum\beta_i=1$. Very small denominators amplify errors. The implementation declines unresolved geometries and nonpositive estimates.

## Exactly which measurements are ambiguous?

Suppose two mass triples give the same relative accelerations at every observed state. Their differences must satisfy $\Delta m_i\,s=\Delta M\,F_i$.

- If $\Delta M=0$ and the triples differ, $s=0$. In a noncollinear triangle the only linear relation among the three sides is closure up to a scalar. The three inverse cubes must therefore agree. On a line, the two arrows pointing one way are both shorter than the arrow pointing back, so their inverse squares cannot cancel it. Thus **every measured triangle is equilateral**. The total mass is determined and any positive split of it works.
- If $\Delta M\ne0$, each $F_i$ is a fixed multiple $b_i=\Delta m_i/\Delta M$ of $s$. **Every measured state is collinear with the same labelled spacing ratios.** This follows because the magnitudes are inverse squared lengths. Conversely such a family gives $F_i=b_i s$ with constant $b_i$ and $\sum b_i=1$. Adding a sufficiently small multiple of $(b_A,b_B,b_C)$ preserves positivity and all measured accelerations.

These are the only failures. Two different collinear spacing ratios suffice. Even one straight configuration and one equilateral configuration together suffice. The statement concerns exact positions and relative accelerations. For an entire continuous record the same test applies across all times.

[Lean](../formal/Mass.lean) verifies the algebraic criterion with an arbitrary index set. Package the three $F_i$ entries at a given coordinate and time as a row $r$. Write $T(r)$ for its sum. The output row is $mT(r)-T(m)r$. The map on triples is injective exactly when some two rows $r,u$ satisfy $rT(u)-T(r)u\ne0$. If every pair cancels, either all rows sum to zero or a row with nonzero sum is itself in the null space. The geometry and positivity argument above are separate.

## How accurate can the masses be?

Suppose the geometry is exact. Let $\epsilon$ bound the Euclidean norm of the entire error in the measured side accelerations, including any error from time sampling or unmodelled forces. Let $\rho$ be the smallest residual over real mass triples. If $\rho>\epsilon$, **no triple fits**. Otherwise put $S=|s|^2$ and $P=\sum_i |P_i|^2$. When both are positive, every compatible triple satisfies

$$
|m_i-\hat m_i|\ \le
\sqrt{\epsilon^2-\rho^2}\,\sqrt{\frac{\beta_i^2}{P}+\frac{2}{3S}} .
$$

Here $\hat m$ is the least-squares fit. The formula gives the exact worst case for each mass separately over real triples. It stays sharp for positive masses whenever the extremizers remain positive. With a stricter prior it is still an upper bound.

**Proof.** Write $z=\sum_i(m_i-\hat m_i)$ and $u_i=m_i-\hat m_i-\beta_i z$, so $\sum u_i=0$. Changing the masses changes each predicted acceleration by $u_i s-zP_i$. The two terms are perpendicular. The least-squares residual is perpendicular to every fitted change, so the squared residual becomes exactly

$$
\rho^2 + P z^2 + S\sum_i u_i^2.
$$

The last sum is at least $3u_i^2/2$, with equality when the other two entries are $-u_i/2$. Cauchy–Schwarz on $\beta_i z+u_i$ gives the claimed radius. To attain either endpoint choose $(z,u_i)$ proportional to $(\beta_i/P,2/(3S))$ with the desired sign and use the remaining error budget in full. The two opposite choices then fit the very same observation. No estimator can have a smaller worst-case error on that observation if both endpoints are allowed. Lean checks the squared scalar inequality after the orthogonal decomposition.

~~~sh
python3 -B scripts/weigh_triangle.py --acceleration-error 0.0001
~~~

For the default data the residual is about $8.19\times10^{-6}$. **If** the combined acceleration error is at most $0.0001$, the three radii are about $0.001004$, $0.000651$ and $0.000669$ model mass units. This budget is illustrative. The residual alone cannot tell us the true error. A small $S$ near an equilateral triangle or a small $P$ near a fixed collinear shape makes estimation sensitive.

## What three video frames give you

For equal time spacing $h$, use the central differences of the positions at the middle time,

$$
v\approx\frac{x_+-x_-}{2h},\qquad
a\approx\frac{x_+-2x_0+x_-}{h^2}.
$$

For adjacent steps of velocity Verlet these identities are exact in real arithmetic. Subtract the two half-kick formulas for the displacements to recover the acceleration and add them to recover the velocity. The browser saves only one of every eight steps. For a smooth orbit the estimates then carry finite-spacing error. A smaller spacing also amplifies position noise in the second difference by up to $4/h^2$ per coordinate before the geometry is used. Three ordinary photographs, unknown perspective, noisy data and unknown forces do not have an exact three-frame guarantee.
