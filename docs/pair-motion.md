# Many bodies, one missing bit

[Current three-body model](../README.md) · [Lean proof](../formal/OneBit.lean) · [Unknown forces](masking.md) · [Noisy measurements](observation-time.md)

**How many futures fit one snapshot?** At a single instant, measure every labelled pair's squared distance, how fast it is changing, and how fast that rate is changing.

**At most two** for any finite number $N\ge 3$ of Newtonian point masses in three dimensions. The measurements must be exact and physically possible, the masses positive and known, $G$ known, and positions distinct. A future means all labelled distances on the common interval of regular motion. We ignore a common translation, uniform drift, rotation or reflection.

The bit answers one yes-or-no question **after** observing all those numbers. For the example below, did the triangle initially spin clockwise when viewed from above? Either answer fits the readings. A single extra sign can select the right motion. The theorem alone gives no odds for the two answers. A [radial push and four angle readings](four-readings.md) can test the sign, with a bound on uncertainty.

The full snapshot contains $3N(N-1)/2$ numbers. If four bodies form a tetrahedron, [just $4N-10$ links](range-snapshot.md) suffice to reconstruct it, with three numbers per link. Unknown forces change the inference from that snapshot. They can even [keep the spin hidden from a perfect continuous record](masking.md).

- For **any** $N\ge 3$, two genuinely different distance histories can fit. With four or more bodies spanning 3D, the ambiguity requires a special pattern of velocities.
- For **three**, we can compute the two candidates and identify a single third, fourth or fifth derivative that distinguishes them whenever their distance histories differ.
- For an **initial tetrahedron**, [even six derivatives can agree](tetrahedron.md) before a seventh distinguishes the two spins. A general finite bound follows from the force matrix.
- With **measurement error**, even the initial snapshot can admit a continuum of states. We derive a [small-error limit](observation-time.md) for distinguishing the two groups of three-body motions.

## Why a prediction can fail

- **Missing information.** Two different full initial states can produce the same distance measurements. Simulating both makes this uncertainty visible.
- **Sensitivity.** Each full initial state has a unique solution because the force is smooth away from collision. In chaotic regimes, tiny initial errors can grow rapidly. [Regular motions also exist](https://www.scholarpedia.org/article/KAM_theory_for_the_three-body_problem). The example below requires no assumption of chaos.
- **Randomness.** In [standard Brownian motion](https://www.stat.uchicago.edu/~lalley/Courses/313/WienerProcess.pdf), future increments are random even given the entire past. In a fluid, [molecular impacts](https://farside.ph.utexas.edu/teaching/355/Surveyhtml/node218.html) motivate that model. Here each candidate obeys deterministic equations. The two candidates need not be equally likely.
- **Numerical error.** Finite steps and rounding can change a computed answer. We check shorter steps and another set of equations below.

## Proof for any number of bodies

### Step 1 · Four vectors admit at most two completions

First consider three bodies. Put $p=B-A$, $q=C-A$, $u=p'$, $v=q'$ and $s=(x,y,z)=(|p|^2,|q-p|^2,|q|^2)$. Write $D=p\cdot q=(x+z-y)/2$. For any edge vector $r$, Newton's law gives $r''$ as a known linear combination of $p,q$ once the distances are known. Thus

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

### Step 2 · Compress any proposed three solutions to four vectors

Choose one body as the origin at each time. Write the other relative positions as columns of $X$ and their relative velocities as columns of $V$. The complete snapshot fixes

$$
X^\top X,\qquad V^\top V,\qquad M+M^\top,\quad M=X^\top V .
$$

Indeed, all position dot products follow by the cosine rule. So do the velocity dot products after subtracting the acceleration term as in step 1. This subtraction uses **all** the bodies, since each acceleration is a sum of position differences with known inverse-cube weights. Differentiating the position products gives the symmetric cross terms.

If three distinct relative states fit, they have different $M_1,M_2,M_3$, since the full Gram matrix fixes the state up to the symmetries already removed. Pick two common vectors of coefficients $h,\ell$ making the three numbers $h^\top M_i\ell$ distinct. Such a choice exists since each forbidden equality is the zero set of a nonzero polynomial and their product is nonzero as a polynomial.

Now use **the same two linear combinations** in every proposed state,

$$
p=Xh,\quad q=X\ell,\quad u=Vh,\quad v=V\ell.
$$

These dot products give the matrix in step 1. Since the sum of the two mixed terms is fixed, the three values of $b$ would be distinct. Step 1 rules this out. These combinations need not be physical orbits. Only their instantaneous dot products matter. This argument also covers collinear and planar systems.

The [Lean proof](../formal/README.md) uses finite sums with repetitions in place of a generic choice. It verifies the at-most-two bound on the full mixed matrices from the three sets of Gram data. The reduction to those inputs and the implications for the differential equations are given here.

### Step 3 · Show the bound is sharp for every body count

Set $G=1$ and all masses to one. Start $A=(0,0,0), B=(1,0,0), C=(0,2,0)$ and add $N-3$ bodies at $(0,0,j)$ for $j=1,\ldots,N-3$. Give every point $r$ velocity $\sigma Jr$ where $J(x,y,z)=(-y,x,0)$ and $\sigma=\pm1$. No body is held fixed.

Every squared distance has zero initial rate. Reversing all velocities preserves the second derivatives as well. Since the force weights have zero derivative, each acceleration satisfies $a'=\sigma Ja$ at that instant. Consequently

$$
(AB^2)'''=4(v_B-v_A)\cdot(a_B-a_A)=8\sigma(5^{-3/2}-1/8).
$$

Only $C$ contributes to the difference of the two $y$ accelerations. Thus the histories differ for **every** $N$, including a noncoplanar tetrahedron at $N=4$. The [direct simulation](../scripts/many_body.py) evolves every mass by velocity Verlet. At $t=0.1$ for four bodies it gives $AB^2\approx0.985572$ and $0.985667$.

### When is the missing bit needed?

For a fixed set of positions **spanning 3D**, almost every choice of velocities gives a unique relative state. The exceptional pattern has a simple geometric description. Project onto a suitable plane. The projected relative velocities must be a common expansion plus a nonzero common rotation. Reversing just that rotation gives the second state. Velocities along the axis are unrestricted.

To see necessity, align the positions of two solutions. Their velocity difference $E$ satisfies $X^\top E+E^\top X=0$. For any $h$ with $Xh=0$, we have $X^\top Eh=0$, hence $Eh=0$ since $X$ spans 3D. Thus $E=DX$ and $D$ is a nonzero skew matrix. It acts as a multiple of a quarter turn $J$ on a plane and vanishes on its normal.

Let $z_i$ be each projected position and $w_i$ the corresponding projected **mean** velocity of the two states, relative to the reference body. Equality of the velocity Gram matrices gives

$$
w_i\cdot Jz_j + w_j\cdot Jz_i=0 .
$$

The diagonal equations force $w_i=\alpha_i z_i$ for nonzero $z_i$. Two independent projected positions force a common $\alpha$ by the off-diagonal equations. They also force $w_i=0$ for $z_i=0$. The two projected velocities are therefore $\alpha z_i\pm\omega Jz_i$. Conversely these choices preserve every relative speed and range rate, so they give identical snapshots.

For fixed spanning positions the exceptional velocities are parametrized by two axis coordinates, two rates and $N-1$ axial velocities. These smooth families have at most $N+3<3(N-1)$ dimensions, hence measure zero in relative velocity space. Two different states can still have identical distance histories through symmetry. Step 3 gives an example where they differ.

## Three bodies · Which measurement distinguishes them?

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
python3 scripts/many_body.py 4
python3 scripts/observation_time.py
python3 -B -m unittest discover -s scripts -p 'test_pair*.py' -v
```

The three-body demo computes both endpoints from the first three rows of the table. The [independent Cartesian calculation](../scripts/test_pair_cartesian.py) differentiates the vector forces directly and advances a Taylor expansion. Tests check derivatives through order five, both trajectories at all 701 times against Cartesian motion and a half-step run (absolute tolerance $10^{-8}$ in squared distance), and the first distinguishable sample. The many-body demo is a forward example, with a small CLI range of 3–32 bodies. The [current paper](../academic_paper.pdf) treats the full 3D motion.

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

For known vectors use `python3 scripts/pair_motion.py --ic path/to/ic.json` with the [archived Rust CLI](../archive/threebody-cli/README.md)'s uncharged three-body initial conditions, positive masses and $G=1$. The output is squared distances. Translation and common velocity cancel. This fixed-step RK4 experiment has no softening, EM, collision handling or long-term accuracy guarantee. Check smaller steps near close encounters.

## Further research

- **Is seven sharp for all tetrahedra?** The [force matrix test](tetrahedron.md) gives a cutoff between 7 and 683 for initially noncoplanar tetrahedra and proves seven sharp in one symmetric family.
- **Which sensors can be dropped?** [Four moving anchors](range-snapshot.md) suffice in a spanning configuration. How well can a sparse network handle errors or an almost flat tetrahedron?
- **How common are orbits that travel arbitrarily far and return repeatedly in both time directions?** The [zero-measure conjecture, Conjecture 1.2](https://web.mat.upc.edu/tere.m-seara/articles/GuardiaLSCMP2025legal.pdf#page=3) is a broader open problem. A finite simulation can count returns before a deadline but cannot settle an infinite-time measure claim.

## Context and priority

There is a precise precedent for the generic triangle count. For two columns, the known Gram data specify $\|(sX+tV)(a,b)^\top\|^2$. This is a quadratic form on the quadric surface with homogeneous coordinates $[sa:sb:ta:tb]$ in $\mathbb P^3$. Its three-square representations correspond to the three coordinate rows up to orthogonal equivalence. [Blekherman, Plaumann, Sinn and Vinzant, Theorem 2.15](https://arxiv.org/pdf/1606.04387#page=14) gives exactly two representations for a generic nonnegative form there. The proof above handles nongeneric inputs and arbitrary numbers of labels in the same elementary framework.

The foundation is Lagrange's reduction, presented in [Albouy, pp. 3–5, equation (5)](https://perso.imcce.fr/alain-albouy/Albouy_Nankai09_2004.pdf#page=5). [Tisserand, vol. I, chapter VIII, pp. 135–138](https://upload.wikimedia.org/wikipedia/commons/2/20/Trait%C3%A9_de_m%C3%A9canique_c%C3%A9leste_%28IA_gri_33125000752077%29.pdf#page=151) discusses the classical quartic for the missing scalar. [Chenciner's survey](https://arxiv.org/abs/1111.1334) treats the general $N$-body reduction. Closely related reconstruction work includes [kinetic Euclidean distance matrices](https://arxiv.org/abs/1811.03193) and [relative kinematics of mobile networks](https://arxiv.org/abs/1807.11296). The claims here are supported by the arguments above. Historical priority and novelty of the proposed research questions remain unverified.
