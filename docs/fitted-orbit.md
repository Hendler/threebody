# How a curved force prediction helps a nearly circular pair

Three masses move in three dimensions. Two orbit each other tightly while the third pulls from farther away. **Fit each pull to a curve that can turn.** A circular orbit then needs no correction in exact arithmetic. A small departure from circular motion causes a correspondingly small integration error.

For the inclined example below, after one nominal inner orbit in **64 steps**, the final error is about **one part in a billion**. A sixth-order three-point Hermite comparison has about **360 times** this error on the same grid. The sixth-order method wins easily on several other motions. The comparison measures numerical error against the same Newtonian equations. It says nothing about errors in the physical laws, initial observations or real satellite ephemerides.

[Solver and benchmark](../scripts/fitted_orbit.py) · [Tests](../scripts/test_pair_fitted.py) · [Two-arrow mechanics](turning-plane.md)

## What changes in one step?

Take unit gravitational constant, positive point masses and no other forces. Store two directed edges and their rates, plus the center of mass and its constant velocity. The third edge closes the triangle. For each directed edge, let $r$ be its vector, $u=\dot r$, $a=\ddot r$ and $F=r/|r|^3$. All three pair pulls enter the ordinary Newtonian relative acceleration. The same linear combination of pair corrections advances either arrow. Center motion is exact.

Use the local curve $P''=-kP$ with $P(0)=F$ and $P'(0)=J=\dot F$. The best scalar $k$ in the least-squares problem $\min_k |F''+kF|^2$ is

$$
\boxed{k=-\frac{F\cdot F''}{|F|^2}
=\frac{3|u|^2+2r\cdot a}{|r|^2}-9\left(\frac{r\cdot u}{|r|^2}\right)^2.}
$$

Indeed, writing $b=(r\cdot u)/|r|^2$ gives $J=(u-3br)/|r|^3$. Differentiate again and take the dot product with $F$. The leading predictor error is perpendicular to the force. Each edge gets its own $k$ using accelerations already available. Positive $k$ gives trigonometric functions, negative $k$ gives hyperbolic functions.

Let $s=h^2k$ for time step $h$, and put

$$
L(s)=\frac{\sin\sqrt s}{\sqrt s},\quad
C(s)=\frac{1-\cos\sqrt s}{s},\quad
D(s)=\frac{1-L(s)}s,\quad
B(s)=\frac{1-(\sqrt s/2)\cot(\sqrt s/2)}s.
$$

Use their real analytic continuations through zero, with values $1,1/2,1/6,1/12$. The code uses short series near zero and rejects $|s|\ge\pi^2$. That guard alone cannot detect every underresolved encounter.

1. **Predict.** Integrate $P$ once and twice. The pair contributions to velocity and position beyond free drift are $h L F+h^2 C J$ and $h^2 C F+h^3 D J$. Use the usual mass factors to add the contributions. Sample $F_1,J_1,k_1$ at the predicted state.
2. **Correct.** Set $b_*=B(h^2(k+k_1)/2)$. The corrected velocity gains $h(F+F_1)/2+h^2 b_*(J-J_1)$ from this pair. Advance position by the average of the old and corrected velocities times $h$, plus the mass-weighted contributions $h^2 b_*(F-F_1)$. Keep the predicted sample for the next step.

For example, if $r_i=q_k-q_j$ with $(i,j,k)$ cyclic, the mass-weighted sum for any three pair contributions $p_i$ is $m_i(p_j+p_k)-(m_j+m_k)p_i$ for edge $i$. Setting the frequency parameter to zero throughout recovers the ordinary fourth-order Hermite predictor and corrector.

## Exact rotations and the small-tide limit

**Rigid rotation.** Suppose all edges rotate uniformly in a plane at the same angular speed $w$. Then each $F''=-w^2 F$. The predictor samples the true next state. For $Y''=-w^2Y$, substitution of sine and cosine gives

$$
\int_0^h Y(t)\,dt=\frac h2(Y_0+Y_1)+h^2 B(h^2 w^2)(Y'_0-Y'_1).
$$

Apply this first to each force and then to the velocities. The constant center velocity also integrates exactly. Thus both updates reproduce every such motion for $|wh|<\pi$, including unequal-mass equilateral rotations and collinear rigid rotations. Here exactness concerns the mathematical formulas. Rounding and perturbations can grow, especially for unstable orbits.

**Ordinary order.** Away from collisions on a fixed regular interval, the method is fourth order. With exact starting data the predicted position and velocity have local errors $O(h^4)$ and $O(h^3)$ since $P$ matches the first two force coefficients. The corrected integrals with exact endpoints have local error $O(h^5)$ by cubic Hermite quadrature and $B(h^2k)=1/12+O(h^2)$. Using predicted endpoint forces changes the velocity integral by $O(h^5)$ and the position update by at most that order. A lagged sample of the same accuracy at the start preserves the orders, as quantified below.

**An additional factor.** In units of the inner semimajor axis and inverse inner mean motion, let $h$ now denote the dimensionless step. Fix the masses. Give the inner pair initial Kepler eccentricity $e$ at pericenter, and let its semimajor axis divided by initial outer distance be $\epsilon$. Give the outer pair of centers circular two-body initial data. Inclination is arbitrary. On any fixed bounded number of inner periods, for sufficiently small $e,\epsilon,h$, the inner relative position and velocity errors in exact arithmetic satisfy

$$
\boxed{\max_{nh\le T}\big(|X_n-X(nh)|+|U_n-U(nh)|\big)
\le C_T(e+\epsilon^3)h^4.}
$$

The constant can depend on the mass ratios. The bound concerns a fixed horizon in inner units. It gives no uniform estimate over an outer period as $\epsilon\to0$.

**Proof.** Scale the outer displacement $Y$ from the third body to the inner center by the initial outer distance. The inner relative vector is $X$ and its rate is $U$. The two outer forces in outer length units are evaluated at $Y+c_i\epsilon X$, with $c_i$ the two signed mass fractions differing by one. In the scaled inner equation their difference has a prefactor proportional to $\epsilon^2$. The difference itself is $O(\epsilon)$ by smoothness. In the outer equation the weighted sum has a prefactor proportional to $\epsilon^3$. The outer initial speed is $O(\epsilon^{3/2})$.

This counting also holds for the prediction and correction. The frequency parameter is invariant under common length scaling of an edge, its rate and its acceleration. Each outer pair term therefore depends smoothly on the outer argument, its rate and its acceleration, including at both sampled times. The difference divided by $\epsilon$ extends smoothly to zero by integrating the directional derivative along the segment. Rewrite the scaled equations and each update with this divided difference. Replace the common remaining $\epsilon^3$ factor by a separate scalar $\eta$, holding geometry and initial outer speed fixed. At $\eta=0$ the inner equation is Kepler motion alone and the outer motion is uniform. The initial outer speed and $\epsilon$ can be treated as independent small parameters throughout. When also $e=0$, prediction and correction are both exact, by rigid rotation of the inner pair.

For sufficiently small parameters the exact trajectories stay in a compact neighborhood of these regular motions on $[0,T]$. All local error expansions above hold smoothly there, also after one parameter derivative. Hence with $d=e+|\eta|$ the exact-input predictor errors in position and velocity are $O(dh^4)$ and $O(dh^3)$, and the corrected local errors are $O(dh^5)$. This follows by factoring the powers of $h$ by Taylor's formula with integral remainder, then applying the mean value bound in $e,\eta$ to the remaining smooth factors which vanish at $(0,0)$.

To include reused samples let $E_n$ be the corrected state error in both scaled variables and their rates. Let $L_n$ be the sum of the sampled position errors plus $h$ times the sampled velocity errors. Initially both vanish. The predictor depends on the current force with position weight $O(h^2)$ and jerk with weight $O(h^3)$. Its velocity increment has weights one power lower. Dependence on $k$ brings an additional $h^2$. The force uses only position. The jerk and $k$ are smooth in the full sampled state. Thus for a uniform constant $C$,

$$
\begin{aligned}
 L_{n+1}&\le C E_n + C h^2 L_n + C d h^4,\\
 E_{n+1}&\le (1+C h)E_n+C h(L_n+L_{n+1})+C d h^5 .
\end{aligned}
$$

Take running maxima in the first bound and absorb $Ch^2$ for small $h$. Then the second bound gives $\max_{j\le n}E_j\le C_T d h^4$ by iteration, keeping all samples in the regular neighborhood. Put $\eta=\epsilon^3$ to obtain the claim.

## A reproducible comparison

Run from the repository root.

```sh
python3 -B scripts/fitted_orbit.py --case inclined --steps 64
python3 -B scripts/fitted_orbit.py
python3 -B -m unittest discover -s scripts -p 'test_pair_fitted.py'
```

The first four rows below use the standard orbit presets and their full durations. For the last three take masses $(1,0.001,0.000001)$, initial outer distance one and inclination $\arccos(0.7)$. The outer body and inner center start on a circular two-body orbit. The inner pair starts at pericenter with $(\epsilon,e)$ respectively $(0.001,0)$, $(0.03,0)$ and $(0.001,0.3)$. Evolve all three mutual attractions for one nominal inner period. No force or body is omitted.

For every pair, divide the final position error by its initial separation $r_0$ and the velocity error by $\sqrt{(m_i+m_j)/r_0}$. Take the largest of those six vector-norm ratios. Smaller is better. All columns use **256 steps** except the first RK4 column. H4 and H6 are the ordinary two-point fourth-order and three-point sixth-order Hermite methods in this benchmark.

| Motion | RK4, 64 | RK4, 256 | H4 | Fitted | H6 |
|---|---:|---:|---:|---:|---:|
| Tumbling | 6.39e−4 | 2.69e−6 | 5.98e−6 | 3.07e−6 | 1.31e−7 |
| Straight through | 1.60e−3 | 3.24e−6 | 1.49e−5 | 4.66e−6 | 6.03e−8 |
| Figure eight | 3.58e−3 | 6.08e−6 | 4.18e−5 | 1.45e−5 | 5.22e−7 |
| Equilateral | 2.55e−5 | 7.30e−8 | 4.66e−7 | ≈2e−14 | 1.00e−10 |
| Inclined | 2.09e−5 | 5.96e−8 | 3.81e−7 | 4.13e−12 | 8.18e−11 |
| Wide | 3.93e−5 | 1.16e−7 | 1.02e−6 | 2.77e−7 | 7.67e−10 |
| Eccentric | 3.12e−4 | 7.91e−7 | 5.78e−6 | 8.08e−6 | 2.73e−8 |

At **64 steps** on the inclined case the errors are $1.05\times10^{-9}$ fitted, $3.81\times10^{-7}$ H6, $1.01\times10^{-4}$ H4 and $2.09\times10^{-5}$ RK4. At the same 64 steps the fitted errors at radii 0.004, 0.002 and 0.001 are approximately $6.77\times10^{-8}$, $8.41\times10^{-9}$ and $1.05\times10^{-9}$. Each halving cuts error by about eight, consistent with the cubic factor.

**Work and reference.** With $N$ steps H4 and fitted take $N+1$ evaluations of all three pair forces and jerks. The fit also computes three curvatures and scalar functions. H6 uses $N+3$ evaluations including a backward H4 starter and its corrected sample. Its predictor integrates the cubic through the previous two force-and-jerk samples and its corrector integrates the quintic through three. Cartesian RK4 uses $4N$ force-only evaluations. Counts are different operations. The table makes no claim of identical wall time. This is a one-step-history saving relative to H6, with no improvement guaranteed at high eccentricity or for long runs.

The reference integrates the three Cartesian positions independently of the edge solver using a degree-18 Taylor polynomial on each of 128 steps. For squared separation $s$ the inverse cube $f$ satisfies $2sf'=-3s'f$, giving successive coefficients by convolution. Repeating with 64 steps changes the reference by $3.52\times10^{-10}$ in the tumbling case and under $2\times10^{-13}$ elsewhere, including about $5.2\times10^{-15}$ for the inclined case. This measures convergence. A rigorous error enclosure would require additional work. The equilateral fitted result is at the rounding floor. The tests additionally compare the Taylor solver with Cartesian RK4, and check the rigid solutions directly.

## Prior work and scope

[Makino and Aarseth (1992)](https://academic.oup.com/pasj/article/44/2/141/8052443) developed gravitational Hermite integration. [Dittmann (2024)](https://arxiv.org/abs/2410.17311) treats multi-point Hermite methods. [Gautschi (1961)](https://www.cs.purdue.edu/homes/wxg/selected_works/section_10/014.pdf) developed trigonometric fitting for ODEs. The candidate contribution here is the edgewise signed curvature choice, fitting both the prediction and correction, with the small-tide error estimate. Historical priority, external review and formal verification of this analysis remain open.
