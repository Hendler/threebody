# Three bodies, one missing bit

[One-page note](pair-motion.pdf) · [Simulator](../scripts/pair_motion.py) · [Earlier paper check](paper-check.md)

**What can a triangle tell us?** Suppose we can measure the three squared distances, how fast each is changing, and how fast those rates are changing. We know which body is which. We take all nine readings at the same instant. How many different futures could agree with them?

**At most two**, for exact, physically possible data from three point masses in three dimensions under Newtonian gravity. We assume known positive masses, known $G>0$, and no collision. A future means the three labelled distances over time, up to the first collision. Absolute position, orientation and uniform drift are out of scope.

Two candidates can agree through the fourth time derivative. One suitably chosen fifth derivative always suffices in that case. This is a corollary of classical mechanics. It gives an information bound without assuming any probability distribution over initial conditions.

## Why a prediction can fail

- **Missing information.** Two different full initial states can produce the same nine measurements. Simulating both makes this uncertainty visible.
- **Sensitivity.** Each full initial state has a unique solution because the force is smooth away from collision. In chaotic regimes, tiny initial errors can grow rapidly. [Regular motions also exist](https://www.scholarpedia.org/article/KAM_theory_for_the_three-body_problem). The example below requires no assumption of chaos.
- **Randomness.** In [standard Brownian motion](https://www.stat.uchicago.edu/~lalley/Courses/313/WienerProcess.pdf), future increments are random even given the entire past. In a fluid, [molecular impacts](https://farside.ph.utexas.edu/teaching/355/Surveyhtml/node218.html) motivate that model. Here each candidate obeys deterministic equations. The two candidates need not be equally likely.
- **Numerical error.** Finite steps and rounding can change a computed answer. We check shorter steps and another set of equations below.

## Proof of the two-future bound

Put $p=B-A$, $q=C-A$, $u=p'$, $v=q'$ and $s=(x,y,z)=(|p|^2,|q-p|^2,|q|^2)$. Write $D=p\cdot q=(x+z-y)/2$. For any edge vector $r$, Newton's law gives $r''$ as a known linear combination of $p,q$ once the distances are known. Thus

$$
|r'|^2=\tfrac12(|r|^2)''-r\cdot r''
$$

is known on all three edges. This fixes $U=|u|^2$, $V=|v|^2$ and $W=u\cdot v=(U+V-|v-u|^2)/2$. The rates give $p\cdot u$, $q\cdot v$ and $D'=p\cdot v+q\cdot u$. Only $b=p\cdot v-q\cdot u$ remains. The Gram matrix of the four vectors is

$$
H(b)=\begin{pmatrix}
x&D&x'/2&(D'+b)/2\\
D&z&(D'-b)/2&z'/2\\
x'/2&(D'-b)/2&U&W\\
(D'+b)/2&z'/2&W&V
\end{pmatrix}.
$$

1. The values of $b$ making $H$ positive semidefinite form a closed interval by convexity and continuity. It is bounded since $|D'+b|\le 2\sqrt{xV}$.
2. If three distinct values worked in 3D, the middle matrix would be a strict convex combination of the outer two and singular (four vectors in 3D). A null vector of the middle matrix must have zero quadratic form for **both** outer matrices, hence lie in both kernels. But their difference is invertible. It is a nonzero multiple of a signed permutation matrix.
3. Each endpoint is singular since a positive definite matrix would allow a small extension. A singular positive semidefinite $4\times4$ matrix factors into four vectors in at most three dimensions. Each such Gram matrix determines these vectors up to a common orthogonal transformation. Newton's symmetry and uniqueness give one distance history per endpoint.

This includes collinear configurations and singleton intervals. The bit chooses the lower or upper endpoint. Both can be negative, as the [tests](../scripts/test_pair_motion.py) illustrate.

## Which measurement distinguishes them?

Write $f(w)=w^{-3/2}$. For the edge $AB$, subtract the acceleration of $A$ from that of $B$ to get $p''=ap+cq$ with

$$
a=-G[(m_A+m_B)f(x)+m_C f(y)],\qquad c=Gm_C[f(y)-f(z)].
$$

Interchanging $B,C$ gives $q''=dq+ep$. Differentiating $x$ three times gives $6u\cdot p''+2p\cdot p'''$. Substituting $p''$ and the mixed dot products yields

$$
x'''=\underbrace{4ax'+2a'x+4cD'+2c'D}_{F(s,s')}-2cb,\qquad
b'=(d-a)D+ex-cz .
$$

Cycle the labels for $y,z$. The same $b$ works in each cyclic order. These equations advance the ten scalars $(s,s',s'',b)$ directly.

Compare the three entries **within** each row of the snapshot. Let $k$ be the first row with unequal entries. Pick an edge whose other two entries differ there. For example, choose $AB$ when the difference is between $BC$ and $CA$.

| First unequal row | $k$ | First derivative distinguishing two distinct endpoints |
|---|---|---|
| Squared distances | 0 | Third |
| Rates | 1 | Fourth |
| Second derivatives | 2 | Fifth |
| None | — | Same distance history |

Indeed $c$ vanishes through order $k-1$ and $c^{(k)}\ne0$ on that edge since $f$ is strictly decreasing with nonzero derivative. By successive differentiation the two histories agree through order $k+2$. The known term $F^{(k)}$ uses only derivatives through $k+1$. All terms involving derivatives of $b$ drop out, so the first difference is

$$
\Delta x^{(k+3)}=-2c^{(k)}\Delta b .
$$

If every row ties, $b'=0$ and all three edges obey $x'''=-G(m_A+m_B+m_C)x^{-3/2}x'$ on the equal-edge subspace. Uniqueness keeps the triangle equilateral. No extra measurement is needed.

## A sharp example and a noise limit

Use $G=1$, masses $(1,2,1)$ and $A=(0,0,0)$, $B=(1,0,0)$, $C=(1/2,\sqrt3/2,0)$. At a vertex $(X,Y,0)$ give initial velocity $(-\sigma Y,\sigma X,0)$ and add $(0,0,1)$ at $C$ only. The two spins $\sigma=\pm1$ give $b=-\sigma\sqrt3$. Substitution gives these exact rows at time zero.

| Derivative order | $AB^2$ | $BC^2$ | $CA^2$ |
|---|---:|---:|---:|
| 0 | 1 | 1 | 1 |
| 1 | 0 | 0 | 0 |
| 2 | −6 | −4 | −4 |
| 3 | 0 | 0 | 0 |
| 4 | 30 | 13 | 10 |
| 5 | 0 | $-6\sigma\sqrt3$ | $12\sigma\sqrt3$ |

The two predictions for $CA^2$ separate initially as $(\sqrt3/5)t^5+O(t^6)$. A sensor on $AB$ misses this leading signal.

Suppose the initial nine values are exact and each subsequent squared-distance sample can be wrong by at most $\epsilon$. Both histories can explain the same observations **if and only if** every sampled gap is at most $2\epsilon$. The midpoint works until the two error intervals become disjoint. With continuous sampling the first separation threshold therefore scales as $(10\epsilon/\sqrt3)^{1/5}$ as $\epsilon\to0$ for this pair. This assumes bounded errors with no statistical model.

Numerically, with $\epsilon=2\times10^{-6}$ and samples every $0.001$, the first disjoint intervals occur at $t=0.103$. At $t=0.7$ the two values of $CA^2$ are about 0.268043 and 0.133942. A predictor forced to give a single number from the shared snapshot must miss by at least half their gap (about 0.06705) on one trial. This is a worst-case calculation for this pair.

## Reproduce

From the repository root, with Python 3.11+ and no installed packages required, run

```sh
python3 scripts/pair_motion.py
python3 -B -m unittest discover -s scripts -p 'test_pair*.py' -v
```

The demo computes both endpoints from the first three rows of the table. The [independent Cartesian calculation](../scripts/test_pair_cartesian.py) differentiates the vector forces directly and advances a Taylor expansion. Tests check derivatives through order five, both trajectories at all 701 times against Cartesian motion and a half-step run (absolute tolerance $10^{-8}$ in squared distance), and the first distinguishable sample. Use `just pair-paper` with pdfLaTeX, Latin Modern and TikZ to regenerate the [one-page PDF](pair-motion.pdf) and plot.

```python
from scripts import pair_motion as pm

m = (1, 2, 1)
data = (1, 1, 1, 0, 0, 0, -6, -4, -4)  # AB, BC, CA in each row
print(pm.candidates(m, data))           # approximately (-1.732, 1.732)
obs = pm.observation(m, data)
print(pm.EDGES[obs.edge], obs.order)    # CA 5
b = obs.recover(12 * 3**0.5)           # measured fifth derivative
print(pm.step(m, (*data, b), 0.001)[:3])
```

The numerical endpoint finder eliminates the position block of $H$ and locates the two zeros of the remaining matrix's smallest eigenvalue. It requires a well-separated pair of solutions and a noncollinear triangle. It can decline ill-conditioned or unique cases. `observation` assumes realizable exact input and compares ties literally. Near ties, roundoff or noisy derivative estimates can swamp a small coefficient. It chooses the largest absolute coefficient for equal error bounds on that derivative.

For known vectors use `python3 scripts/pair_motion.py --ic path/to/ic.json` with the Rust CLI's uncharged three-body initial conditions, positive masses and $G=1$. The output is squared distances. Translation and common velocity cancel. This fixed-step RK4 experiment has no softening, EM, collision handling or long-term accuracy guarantee. Check smaller steps near close encounters. The Rust simulator is unchanged.

## Open questions

- **How much history is enough when all nine inputs are uncertain?** A first experiment could vary sensor precision and sample cadence near equilateral shapes, fit both candidates to an initial time window, then score interval coverage and width on the same later times. The two-endpoint theorem assumes exact initial readings.
- **What replaces one bit for four bodies?** The [general Gram reduction](https://arxiv.org/abs/1111.1334) has more unknown cross terms. Start with four labelled masses spanning 3D and ask for a sharp bound on distinct distance histories with identical first three rows. The one-parameter interval proof is specific to three bodies.
- **How common are orbits that travel arbitrarily far and return repeatedly in both time directions?** The [zero-measure conjecture, Conjecture 1.2](https://web.mat.upc.edu/tere.m-seara/articles/GuardiaLSCMP2025legal.pdf#page=3) is a broader open problem. A finite simulation can count returns before a deadline but cannot settle an infinite-time measure claim.

The first two are project research directions. Their status as new questions is unverified. The foundation is Lagrange's reduction, presented in [Albouy, pp. 3–5, equation (5)](https://perso.imcce.fr/alain-albouy/Albouy_Nankai09_2004.pdf#page=5). [Tisserand, vol. I, chapter VIII, pp. 135–138](https://upload.wikimedia.org/wikipedia/commons/2/20/Trait%C3%A9_de_m%C3%A9canique_c%C3%A9leste_%28IA_gri_33125000752077%29.pdf#page=151) discusses the classical quartic for the missing scalar. We make no priority claim for the endpoint argument or the derivative bound.
