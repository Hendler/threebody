# How much force can hide a spin?

[Earlier paper](archive/hiding-spin.pdf) · [Experiment](../scripts/mask_spin.py) · [Lean proofs](../formal/Check.lean) · [Forecasting in wind](forecast.md)

Two triangles spin in opposite directions. Under gravity alone their side lengths eventually reveal which is which. Could two different sets of small, unmeasured forces make **every distance reading identical for the entire experiment**, even with perfect instruments?

Yes. The relevant quantity is the smallest **acceleration** budget that could do it. For the example below this is $\sqrt3\,T^3+O(T^4)$ for duration $T$. Equivalently, reducing the acceleration uncertainty eightfold halves the longest ambiguous time to leading order. This is a worst case, with no probabilities assigned to the inputs.

## What is being optimized?

Use dimensionless units, $G=1$, positive point masses, and regular motion in 3D. For trial $\sigma\in\{+1,-1\}$ write

$$
\ddot Z_i^\sigma=g_i(Z^\sigma)+u_i^\sigma(t), \qquad
g_i(X)=\sum_{j\ne i}m_j\frac{X_j-X_i}{\|X_j-X_i\|^3}.
$$

Both trials start at the same positions with two specified sets of velocities. Write $X^\sigma$ for the paths without inputs. The output $h(X)$ lists all labelled squared distances. The observer sees that output continuously and has no direct velocity or input measurements.

Let $C(T)$ be the infimum of $\max_{\sigma,i}\operatorname{ess\,sup}_{0\le t\le T}\|u_i^\sigma(t)\|_2$ over bounded measurable inputs making $h(Z^+)=h(Z^-)$ throughout $[0,T]$. The initial positions and velocities of each trial stay fixed. An acceleration cap $A$ allows forces of magnitude up to $m_i A$ on body $i$. **The two trials can have different inputs, and different bodies can receive different inputs.** A common uniform acceleration in pure gravity changes no relative motion.

## A short-time law for three or more bodies

Suppose the initial configuration $x$ is a noncollinear triangle or spans 3D. Assume the first difference of the unforced traces is

$$
h(X^+(t))-h(X^-(t))=a\,t^n+O(t^{n+1}),\qquad a\ne0,\quad n\ge3 .
$$

Let $R$ be the derivative of the squared-distance map at $x$. For an array of displacements $w$, define

$$
(Rw)_{ij}=2(x_j-x_i)\cdot(w_j-w_i),\qquad
q(a)=\min_{Rw=a}\max_i\|w_i\|_2 .
$$

**Claim.** As $T\downarrow0$,

$$
C(T)=\frac{n(n-1)}2\,q(a)\,T^{n-2}+O(T^{n-1}).
$$

Thus the leading cost of hiding a continuous history can be computed by a single finite-dimensional convex optimization at the starting configuration. Each constraint on $w$ is linear or a bound on a vector norm. The order of the signal loses two powers of time because we can perturb accelerations.

### Why a solution of $Rw=a$ exists

Use a moving origin at one vertex and orthonormalize two independent edges for a triangle or three for a spanning configuration. Write $H(X)$ for the coordinates of the bodies in that frame. Near $x$ both the frame and $H$ are analytic. Also $H$ is an analytic function of the distance data there. Indeed, the cosine rule gives every dot product of the edges. Gram–Schmidt then uses only arithmetic and square roots with positive radicands. A triangle has zero third coordinate in its own frame. With four or more bodies, use the same three independent edges for every point.

Consequently $H(X^+)-H(X^-)=b\,t^n+O(t^{n+1})$ for some $b$. Mapping the coordinates back by the initial frame rotation gives a displacement with $Rw=a$, by differentiating $h$ at the common starting shape. A minimizing $w$ exists by compactness of bounded closed sets in finite dimensions. On the image of $R$, $q$ is a norm and hence Lipschitz in Euclidean coordinates.

### Upper bound by construction

Fix a minimizing $w$. Set $Y^\sigma=X^\sigma-\sigma w t^n/2$. Taylor expansion gives $h(Y^+)-h(Y^-)=O(t^{n+1})$. Keep $Z^+=Y^+$. Place the normalized shape $H(Y^+)$ in the moving frame and origin of $Y^-$. Call the result $Z^-$. This matches every distance exactly and changes $Y^-$ by only $O(t^{n+1})$.

All these paths are analytic near zero, so the correction's second derivative is $O(t^{n-1})$. They preserve the prescribed initial positions and velocities. The gravitational acceleration changes by $O(t^n)$ relative to the corresponding unforced trial. The actual required inputs are therefore

$$
u_i^\sigma(t)=\ddot Z_i^\sigma-g_i(Z^\sigma)
=-\sigma\,\frac{n(n-1)}2 w_i\,t^{n-2}+O(t^{n-1}).
$$

This proves the upper bound on the whole interval. For a triangle the code uses the mean of the two unforced squared-length triples as a symmetric target. It is a valid triangle for small $t$ by strict triangle inequalities and differs from either adjusted triple by $O(t^{n+1})$. This averaging step need not work for a larger system.

### Lower bound for arbitrary inputs

By the upper bound it suffices to consider input budgets $B\le K T^{n-2}$ with a fixed $K$ larger than the proposed leading coefficient. On a common small collision-free neighborhood the gravity field is Lipschitz. Integrating twice gives uniform changes from the corresponding unforced paths of $O(BT^2)$ in position and $O(BT)$ in velocity. For example, the maximum position change $E$ obeys $E\le (B+L E)T^2/2$ for a fixed Lipschitz constant $L$. A first-exit argument keeps the paths in that neighborhood for small $T$.

For an edge vector $r$, $(\|r\|^2)''=2\|\dot r\|^2+2r\cdot\ddot r$. The changes in all terms other than the direct inputs cost $O(T^{n-1})$. Replacing each input projection's edge by its initial value adds at most $O(TB)$. Equality of the two traces thus implies, almost everywhere,

$$
R(u^-(t)-u^+(t))=n(n-1)a\,t^{n-2}+O(T^{n-1}).
$$

Taking $q$ on the image gives $2B\ge n(n-1)q(a)t^{n-2}-O(T^{n-1})$. Take times approaching $T$ from below. The constants are uniform in the admissible inputs, so the inequality passes to the infimum. No time derivative of an input or attainment of the infimum is needed.

## An exactly solvable example

Put $r=\sqrt3$ and take masses $(1,4,1)$ at $A=(0,0,0), B=(1,0,0), C=(1/2,r/2,0)$. Give each point $(x,y,0)$ velocity $(-\sigma y,\sigma x,0)$ and add unit vertical speed at $C$. This example uses a heavier middle body than the [sensor noise example](observation-time.md). The choice makes the largest single-edge lower bound attainable on all three edges at once.

The [edge equations](pair-motion.md#three-bodies--which-measurement-distinguishes-them) give the following unforced derivatives at zero.

| Order | $AB^2$ | $BC^2$ | $CA^2$ |
|---|---:|---:|---:|
| 0 | 1 | 1 | 1 |
| 1 | 0 | 0 | 0 |
| 2 | −10 | −8 | −8 |
| 3 | 0 | 0 | 0 |
| 4 | 66 | 45 | 36 |
| 5 | 0 | $-6\sigma r$ | $24\sigma r$ |

For a direct check, write $p=x_j-x_i$, $q=x_k-x_i$, $f_{ij}=\|p\|^{-3}$. Then $p''=\alpha p+\beta q$, with $\alpha=-(m_i+m_j) f_{ij}-m_k f_{jk}$ and $\beta=m_k(f_{jk}-f_{ki})$. Initially $\alpha=-6$, $\beta=0$ and all $f'=0$. Thus $p'''=-6p'$, all squared-length third derivatives vanish, $f'''=0$, and the three $f''$ equal $(15,12,12)$. The fourth and fifth derivatives of $p$ are $(36+\alpha'')p+\beta''q$ and $(36+3\alpha'')p'+3\beta''q'$ respectively.

Subtract the two rows of fifth derivatives and divide by $5!$. Then $n=5$ and $a=(0,-r/10,4r/10)$. Since the edge $CA$ has unit length, $|(Rw)_{CA}|\le4\max_i\|w_i\|_2$. Equality is possible with

$$
(w_A,w_B,w_C)=\frac1{20}\big((-r,-3,0),\,(-r,3,0),\,(r,3,0)\big).
$$

These vectors satisfy all three equations, so $q(a)=r/10$. The short-time law gives $C(T)=r T^3+O(T^4)$. Since feasibility for a longer interval implies feasibility on every shorter one, the supremum duration at budget $A$ satisfies $T_{\rm hide}(A)\sim(A/r)^{1/3}$ as $A\downarrow0$. This applies to these two starting states and this output. A measurement of the sign of $B$'s initial $y$ velocity would decide the spin immediately in the given frame.

## One smooth field shared by both trials

The same two starts can be hidden by **one** smooth acceleration field. A limit on how rapidly that field varies in space changes the price. Write $C_L(T)$ for the least possible global amplitude (infimum of $\sup_{y,t}\|u(y,t)\|_2$ over $\mathbb R^3\times[0,T]$) when

$$
u_i^\sigma(t)=u(Z_i^\sigma(t),t),\qquad
\|D_yu\|_{\rm op}\le L.
$$

Use one $C^\infty$ field for all bodies and both spins. The field may depend on the time horizon. There is no common bound on higher derivatives. Here the unknown input is acceleration, as before. A drag law that maps a fluid velocity and a body's velocity to a force would require its own analysis.

For the equilateral $(1,4,1)$ example, for **each fixed** $0<L\le\infty$,

$$
\boxed{C_L(T)=
\max\left\{\sqrt3,\ 2\sqrt3-\frac{L\sqrt{21}}6\right\}T^3+O_L(T^4).}
$$

At $L=\infty$ omit the second entry. Smoothness alone costs nothing to leading order. Even the finite cap $L=6/\sqrt7$ permits the original leading coefficient. At $L=0$ masking is impossible for any $T>0$ because a spatially constant input leaves every distance unchanged. The estimate above is not uniform as $L\downarrow0$.

### Why one body controls the price

The two copies of A start with the **same** velocity. Their gravity accelerations agree initially, but their jerks differ by $2Jg_A$ with $g_A=(9/2,r/2,0)$ and $J(x,y,z)=(-y,x,0)$. Every initial distance rate vanishes and the extra vertical velocity cancels between spins. Therefore, for a budget $B=O(T^3)$, the earlier displacement bound gives

$$
Z_A^+(T)-Z_A^-(T)=\tfrac13 Jg_A T^3+O(T^4),\qquad
\|Jg_A\|=\sqrt{21}.
$$

Both B and C separate between trials at first order. For $w=(u^-(T)-u^+(T))/(20T^3)$, the lower-bound calculation gives $Rw=a+O(T)$, $\max_i\|w_i\|\le B/(10T^3)$ and $\|w_A\|\le L\sqrt{21}/60+O_L(T)$ for finite $L$. Smooth inputs permit evaluation at $T$ itself. With $e=(1/2,r/2,0)$ the edge CA requires

$$
e\cdot(w_C-w_A)=r/5+O(T).
$$

Thus the peak norm is at least both $r/10-O(T)$ and $r/5-L\sqrt{21}/60-O_L(T)$. As before, budgets above a large fixed multiple of $T^3$ already satisfy the lower bound.

### A smooth construction attaining both bounds

For any $0\le d\le r/10$, set

$$
w_A=-de,\qquad w_B=w_A+(0,3/10,0),\qquad w_C=(r/5-d)e .
$$

Then $Rw=a$ and $\max_i\|w_i\|=r/5-d$. Indeed $\|w_C\|^2-\|w_B\|^2=3/100-rd/10\ge0$. Choose $d=\min(r/10,L\sqrt{21}/60)-K T$ for finite $L$, with a fixed sufficiently large $K$ and sufficiently short $T$. At $L=\infty$ take $d=r/10$. The analytic construction above works for any of these $w$. Its error estimates are uniform in this compact family, and $u_i^\sigma(t)=-10\sigma w_i t^3+O(t^4)$.

In disjoint fixed balls around the three starts, interpolate the two values for body $i$ by the affine field

$$
F_i(y,t)=u_i^-(t)+
(u_i^+(t)-u_i^-(t))\frac{(y-Z_i^-(t))\cdot D_i(t)}{\|D_i(t)\|^2},
\qquad D_i(t)=Z_i^+(t)-Z_i^-(t).
$$

Although $D_i(0)=0$, the field extends smoothly through zero. Factor out $t^3$ from $D_A$, and $t$ from $D_B,D_C$. The remaining vectors have nonzero limits, and each input difference is divisible by $t^3$. The slope norms are $60d/\sqrt{21}+O(T)$ at A and $O(T^2)$ at B and C.

To enforce the global amplitude, put $b=\max_{\sigma,i,t}\|u_i^\sigma(t)\|$. Apply to each $F_i$ a smooth radial map that is the identity through radius $b$, has derivative norm at most one, and takes values of norm at most $b+T^4$. For example, integrate a smooth scalar slope decreasing from one to zero on $[b,b+T^4]$ to obtain the new radius. Both the radial and tangential stretch are then at most one. Multiply by fixed smooth cutoffs between zero and one supported in the disjoint balls and equal to one near each trajectory. Summing gives a common field with exactly the required values. The cutoffs add only $O(T^3)$ to the slope, so the margin $K T$ ensures the cap for fixed $L>0$. Its amplitude is at most $10(r/5-d)T^3+O(T^4)$, proving the claim.

## Reproduce and check

```sh
python3 -B scripts/mask_spin.py
just proof
```

The demo advances both nominal motions by Cartesian RK4, carries first and second derivatives through the geometric correction and computes the required input at each sample. Its ratio is the maximum input norm **at that time** over both trials and all bodies, divided by $\sqrt3\,t^3$. It tends to one. The [tests](../scripts/test_pair_mask.py) independently integrate the resulting inputs from the original starts. Numerical agreement is a check on the construction. The interval proof is above.

[Lean](../formal/Check.lean) verifies the algebra of the derivative table from the displayed recurrences (`spinSplit`) and the exact minimum of the leading acceleration equations (`maskCost`). The continuous-time estimates, the chain rule reduction and the numerical solver are outside those proofs. See [proof scope](../formal/README.md).

[Unknown-input observability](https://arxiv.org/abs/2201.07610) asks broadly which states can be inferred despite unknown inputs. Here we fix two candidate starts and quantify the least disturbance needed to keep their entire outputs equal. The scaling law and example are proposed research results. Priority and peer review are outstanding. The shared-field result addresses the [review question](https://github.com/Hendler/threebody/issues/3) for an acceleration field with optional spatial slope cap. It is a written argument. The [tests](../scripts/test_pair_tetrahedron.py) check the static optimizer and the spatial slope along the constructed paths.
