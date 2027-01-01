# Which sides keep their rank under gravity?

Drop three masses from rest at the corners of a scalene triangle. Label them so that

$$
a=|B-C|>b=|C-A|>c=|A-B|.
$$

**Look at the mass opposite the middle-length side.** If $B$ is at least as heavy as $A$, then $BC$ stays longest and **$A$ sits in the middle at the first lineup**. If $B$ is at least as heavy as $C$, then $AB$ stays shortest. Each test is sharp as a guarantee over all triangles with this initial ranking.

[Interactive experiment](https://hendler.github.io/threebody/#lineup) · [One page](../academic_paper.pdf) · [Collision bracket](lineup-certificate.md) · [Angle test and two reversals](shape-order.md) · [Lean scope](../formal/README.md)

## Theorem

Take positive masses and $G=1$. For Newtonian gravity use $\alpha=1$. The proof covers every $0<\alpha\le2$ with

$$
\ddot q_i=\sum_{j\ne i}m_j\phi(|q_j-q_i|)(q_j-q_i),
\qquad \phi(s)=s^{-(\alpha+2)}.
$$

The motion stays in the original plane. Let $T$ be the end of the first noncollinear interval. We include collisions as collinear endpoints. A **regular** lineup has three distinct positions.

| Guarantee for every release with $a>b>c$ | Necessary and sufficient condition |
| --- | --- |
| $a$ stays strictly longest through $T$, and the lineup is regular | $m_B\ge m_A$ |
| $c$ stays strictly shortest through $T$ | $m_B\ge m_C$ |
| $a>b>c>0$ through $T$ | $m_B\ge\max(m_A,m_C)$ |
| The lineup is regular, regardless of the final rank | $m_B\ge m_A$ |

In the second row alone, $c(T)=0$ is allowed. When a rank test fails, some triangles reverse that rank arbitrarily soon after release and finish with the wrong rank at $T$. If $m_A>m_B$, **the same initial ordering** permits three outcomes for fixed masses. There are regular lineups with $A$ in the middle, regular lineups with $B$ in the middle, and a binary collision.

[Moeckel, Montgomery and Venturelli](https://arxiv.org/pdf/1109.1089#page=4) posed the equal-mass Newtonian conjecture. [Link, Osburg, Scholz and Quaschner](https://arxiv.org/pdf/2611.41774#page=3) proved the equal-mass result and asked about unequal masses and more bodies in [§5.2](https://arxiv.org/pdf/2611.41774#page=20). [Plato machine](https://www.alphaxiv.org/abs/2612.first-syzygies-common-force-law) treats all side rankings together for more general forces and constructs unequal-mass reversals and collisions. Here we fix one ranking and classify each guarantee separately. We adapt the area and torque argument by tracking a side and its median separately.

## Two rotations control one comparison

Use the physical side and the vector from its midpoint to the third body,

$$
u=A-B,\quad v=C-(A+B)/2,\quad D=u\times v,\quad
K=u\times\dot u,\quad H=v\times\dot v .
$$

Here $\times$ is the signed planar determinant. Choose orientation so $D>0$ before the lineup. Then $D$ is twice the triangle area. For each relabeling choose the same positive-area convention. By differentiating the dot product and determinant,

$$
Q=\frac{a^2-b^2}{2D}=\frac{u\cdot v}{D},
\qquad D^2\dot Q=|v|^2K-|u|^2H.
$$

Write $\phi_s=\phi(s)$. In the basis $(u,v)$, the coefficient of $v$ in $\ddot u$ is $m_C(\phi_b-\phi_a)$. The coefficient of $u$ in $\ddot v$ is $F/4$. Thus

$$
\begin{aligned}
\dot K &=m_C D(\phi_b-\phi_a), & \dot H&=-DF/4,\\
F &=(2m_A+m_C)(\phi_b-\phi_a)+2(m_B-m_A)(\phi_c-\phi_a)\\
  &=(2m_B+m_C)(\phi_b-\phi_a)+2(m_A-m_B)(\phi_b-\phi_c).
\end{aligned}
$$

For example, the $u$ coefficients in $\ddot C$ and $(\ddot A+\ddot B)/2$ are $(m_A\phi_b-m_B\phi_a)/2$ and $(m_A-m_B)\phi_c/2+m_C(\phi_a-\phi_b)/4$. Their difference gives the displayed formula.

If $a>b$ and $F>0$ hold from release, then $K>0$ and $H<0$ for positive times in that interval. Both start at zero. Consequently $Q$ strictly increases. A tie cannot be the first failure while $D>0$.

## Which inequalities sustain themselves?

* **Both tests pass.** While $a>b>c$, the first expression for $F$ is positive. For $b>c$, cyclically replace $(A,B,C)$ by $(B,C,A)$. The second expression becomes $(2m_C+m_A)(\phi_c-\phi_b)+2(m_B-m_C)(\phi_c-\phi_a)>0$. Both normalized gaps increase, so neither ranking can fail before $T$.
* **Only the longest test passes.** Then $m_A\le m_B<m_C$. While $a$ is longest, the first expression for $F$ is positive for $a>b$ and, after exchanging $B,C$, also for $a>c$. These comparisons allow $b$ and $c$ to trade places.
* **Only the shortest test passes.** Then $m_C\le m_B<m_A$. Compare $a>c$ and $b>c$ separately, placing $c$ second in each comparison. In the second expression for $F$ the mass difference is nonnegative, and $\phi_c$ exceeds both other coefficients. Both comparisons persist.

These first-failure arguments also apply when the inequalities are strict for all sufficiently small positive times and one initial gap is zero.

## Why the endpoint counts

Here are the finite-time and energy estimates, including the details needed at a possible collision. The first step follows [Link et al., §3](https://arxiv.org/pdf/2611.41774).

Let $M=m_A+m_B$. Use the two mass-weighted Jacobi columns

$$
Z=\left[
\sqrt{\frac{m_A m_B}{M}}(A-B),\quad
\sqrt{\frac{M m_C}{M+m_C}}\left(C-\frac{m_A A+m_B B}{M}\right)
\right].
$$

The center of mass is fixed, so kinetic energy is $P=\|\dot Z\|_F^2/2$. Write $q_i-q_j=Z\ell_{ij}$ for constant columns $\ell_{ij}$. The potential energy is $-U=-\sum_{i<j}m_i m_j|Z\ell_{ij}|^{-\alpha}/\alpha$. Differentiation gives

$$
\ddot Z=-ZS,\qquad S=\sum_{i<j}m_i m_j \phi(|Z\ell_{ij}|)\ell_{ij}\ell_{ij}^{\mathsf T}>0
$$

since the columns span the plane. Until $T$, $W=Z^{-1}\dot Z$ satisfies $\dot W=-S-W^2$ with $W(0)=0$. Uniqueness gives symmetry by transposition, hence $\dot W$ is negative definite and so is $W$ for $t>0$. Thus $I=\|Z\|_F^2$ decreases. Since $\det Z$ is proportional to $D$, the function $y=\sqrt D$ satisfies

$$
\frac{\ddot y}{y}=\frac{(\operatorname{tr}W)^2}{4}
-\frac{\operatorname{tr}(W^2)+\operatorname{tr} S}{2}<0.
$$

Strict concavity and $\dot y(0)=0$ force $T<\infty$. Conservation of $E=P-U<0$ and homogeneity give

$$
\ddot I=2(2-\alpha)P+2\alpha E,\qquad
\int_0^T P\,dt\le\frac{-\alpha E T}{2-\alpha}
$$

for $0<\alpha<2$, by $\dot I(0)=0$ and $\dot I<0$. Hence all positions have limits by Cauchy–Schwarz. The limiting area is zero, since otherwise the forces stay bounded and the noncollinear solution extends.

The next energy estimates require $\alpha<2$. The [critical case](#at-the-inverse-square-potential) has a different endpoint proof. All torque signs above only need a strictly decreasing coefficient.

For any tracked side or median $w$, the torque signs give $|w\times\dot w|\ge\kappa>0$ on $[t_0,T)$ for any $0<t_0<T$. Therefore

$$
\left|\frac{d}{dt}\log|w|\right|
\le\frac{|\dot w|}{|w|}\le\frac{|\dot w|^2}{\kappa}.
$$

The right side is integrable by the energy estimate, so $w(T)\ne0$. In each protected comparison, $u(T)$ and $v(T)$ are nonzero and parallel. Their dot product cannot vanish. Hence the comparison stays strict at $T$.

When both tests pass, the comparison $a>b$ protects $u=A-B$, so $c(T)>0$. When only the longest test passes, comparing $a$ with both rivals protects both $b$ and $c$ from zero. In either case the lineup is regular, with $A$ between $B$ and $C$. When only the shortest test passes, the same argument protects $a$ and $b$ from zero.

## Why neither mass threshold can be weakened

Start exactly at a tie. Put $A=(r/2,0)$, $B=(-r/2,0)$, $C=(0,h)$ with $r,h>0$, so $a=b=d=\sqrt{r^2/4+h^2}$ and $c=r$. At rest $f=a^2-b^2=2u\cdot v$ has

$$
\dot f(0)=0,\qquad \ddot f(0)=(m_A-m_B)r^2(\phi_d-\phi_r).
$$

Indeed $\ddot u$ is parallel to $u$ at the tie, and $\ddot v$ has $u$ coefficient $F/4$.

* If $m_A>m_B$, choose $d>r$. Then $\ddot f(0)<0$ and the order immediately becomes $b>a>c$. In that order, the longest test passes because $m_A>m_B$. Thus $b$ stays strictly longest up to a regular lineup with **$B$ in the middle**.
* If $m_C>m_B$, take the cyclic tie $b=c=d<a=r$. Now $(b^2-c^2)''(0)=(m_B-m_C)r^2(\phi_d-\phi_r)<0$. The order immediately becomes $a>c>b$. In that order the shortest test passes, so $b$ is strictly shortest at $T$.

Both outcomes persist for nearby strict starts $a>b>c$. To see this even at a binary endpoint, fix $0<s<T$. Concavity gives

$$
s<T\le s+\frac{y(s)}{|\dot y(s)|}.
$$

Solutions depend continuously on the initial positions through $s$. The two bounds squeeze together as $s\uparrow T$, because $y\to0$ and $|\dot y|$ increases. Thus $T$ is continuous. The energy estimate bounds the remaining displacement of each body by a locally uniform constant times $\sqrt{T-s}$, so the endpoint positions are continuous too. The strict opposite rank at any sufficiently small positive time likewise persists under small perturbations. This proves the arbitrarily early reversals and both necessity statements.

## A shape test when the mass test fails

For each comparison $a>b$ with $m_A>m_B$, it suffices to check

$$
a^2-b^2\ \ge\ \delta c^2,\qquad
\delta=\frac{m_A-m_B}{m_A+m_B},
$$

at release. Put $w=v-\delta u/2$, the displacement from the center of mass of $A,B$ to $C$. Now $2u\cdot w=a^2-b^2-\delta c^2$ and $u\times w=D$. Zero angular momentum in the Jacobi coordinates gives

$$
w\times\dot w=-\frac{m_A m_B(M+m_C)}{M^2 m_C}\,K.
$$

While $a>b$, the same kinematic identity as before makes $(u\cdot w)/D$ strictly increasing at positive times. Thus $u\cdot w$ stays nonnegative through $T$, and the bound on $K$ gives $c(T)>0$. This protects $a>b$ even at the endpoint.

Apply this test to each rival with lighter opposite mass than $A$. For any other rival the original torque argument works while $a$ is longest. If all the required shape tests pass, $a$ stays longest and both shorter sides stay positive. In particular **every right or obtuse angle at $A$ works for all masses**, since then $a^2\ge b^2+c^2$. See the [converse when masses can vary](shape-order.md).

## Why a change of middle body forces a binary collision

For $m_A>m_B$, join a strict start giving $B$ in the middle to a right triangle giving $A$ in the middle. Straight interpolation of side lengths preserves $a>b>c$ and the strict triangle inequalities. Along this path the continuous endpoint difference $a(T)-\max\{b(T),c(T)\}$ changes sign. A zero gives two sides tied for longest in a collinear triple, which forces a collision. It remains to rule out a triple collision.

**A monotone quantity for every non-equilateral start.** This is a matrix version of [Montgomery’s Newtonian height argument, equation (2.4)](https://people.ucsc.edu/~rmont/papers/noSyzygies.pdf#page=3). Write $Y_0=Y-\tfrac12\operatorname{tr}(Y)\,\mathrm{Id}$ for the traceless part of a two-by-two matrix. Set

$$
\Delta=\det Z,\qquad N=\Delta W_0,\qquad
X=\frac{Z^{\mathsf T}Z}{I}.
$$

Let $X_e$ be the same normalized Gram matrix for an equilateral triangle with these masses. To see the height connection, put $J=\operatorname{tr}[Z^{\mathsf T}Z(\mathrm{Id}-X_e)]$ and $z=\Delta/J$. Then $\operatorname{tr}[N(X-X_e)]=-(J^2/I)\dot z$ by differentiation. Here $J$ is proportional to $a^2+b^2+c^2$, since the three equal-length edge vectors of an equilateral triangle have outer products summing to a scalar matrix, so $\sum_{i<j}\ell_{ij}\ell_{ij}^{\mathsf T}$ is proportional to $X_e^{-1}$.

Since $(W^2)_0=(\operatorname{tr}W)W_0$, the Riccati equation gives $\dot N=-\Delta S_0$. Differentiating $X$ gives $\dot X=W_0X+XW_0-2\operatorname{tr}(XW_0)X$. Consequently

$$
\frac{d}{dt}\operatorname{tr}\big[N(X-X_e)\big]
=-\Delta\operatorname{tr}\big[S(X-X_e)\big]
+2\Delta\left[\operatorname{tr}(X W_0^2)-(\operatorname{tr}(XW_0))^2\right].
$$

The bracket is nonnegative by Cauchy–Schwarz since $X$ is positive with trace one. To sign the first term, let $r_e$ be the side length of the equilateral triangle scaled to the current $I$. Then $\sum_{i<j}m_i m_j r_{ij}^2=(m_A+m_B+m_C)I$ for both triangles, where $r_{ij}=|q_i-q_j|$. Hence

$$
I\operatorname{tr}\big[S(X-X_e)\big]
=\sum_{i<j}m_i m_j\big(\phi(r_{ij})-\phi(r_e)\big)(r_{ij}^2-r_e^2)\le0.
$$

This inequality is strict initially. Our scalar starts at zero and stays bounded below by a positive constant after any positive time. The boundedness of $X-X_e$ then bounds $\|N\|_F$ away from zero. Yet

$$
\|N\|_F\le\|\operatorname{adj}(Z)\dot Z\|_F
\le\|Z\|_F\|\dot Z\|_F
$$

because a two-by-two adjugate preserves the Frobenius norm. The same integrable logarithmic derivative estimate as for $w$ now gives $\|Z(T)\|_F>0$. Thus the collision on the path is binary. This proves the last row of the theorem without continuing any orbit through a collision.

## At the inverse-square potential

Here $\alpha=2$. The area, torque and monotone height calculations above hold on the open noncollinear interval independently of the energy integral. They give the same classification **including the endpoint**. Assume the start is non-equilateral.

1. **No total collapse.** After any positive time the monotone scalar is at least $\kappa>0$. Hence $-\dot z\ge\kappa I/J^2\ge\kappa/I$ since $0<J\le I$. Positivity of $z$ implies $\int_0^Tdt/I<\infty$. But $I(t)=I(0)+2Et^2$. A zero at $T$ would make the integral diverge. Thus $I(T)>0$.
2. **Endpoint limits.** If all sides stay bounded below, ordinary continuation gives a regular endpoint. Otherwise take a pair $u$ shrinking along a sequence, with outer Jacobi displacement $w$. Write $I=\mu|u|^2+\nu|w|^2$ for the two positive reduced masses. For all sufficiently small $|u|$ the two outer distances stay bounded below. Repeated crossings of a fixed small annulus $\rho/2\le|u|\le\rho$ take infinite time since energy bounds the speed there. Hence $u\to0$. The outer acceleration is bounded, so $w,\dot w$ have limits. This gives a binary endpoint.
3. **Continuous dependence.** The concavity squeeze for $T$ is unchanged. At a regular endpoint use ordinary continuation. At a binary, fix a small tube $|u|<\rho$, $|w-w(T)|<\rho$ where the outer acceleration is bounded. Start at $s$ close to $T$. For nearby launches through $s$, $\dot w(s)$ is uniformly bounded. Until first exit or their endpoint, $w$ stays arbitrarily close to $w(T)$ by shortening the remaining time and shrinking the initial neighborhood. Their explicit $I$ stays arbitrarily close to $\nu|w(T)|^2$, so $\mu|u|^2=I-\nu|w|^2$ also stays arbitrarily small. This rules out exit and gives joint continuity up to the endpoint.
4. **Protected sides survive.** Opposite signed angular momenta bounded away from zero imply $\int_{t_0}^T dt/|u|^2<\infty$ for either vector. Their relative angle is monotone in an interval of length $\pi$. A collapsing side would have $|\dot u|\le C/|u|$ by energy, so $|u|^2\le C'(T-t)$, impossible. A median or outer Jacobi vector cannot vanish at a regular endpoint by its angular momentum, or at a binary endpoint by geometry.

These replacements apply to the ordinary median, mass-weighted median and [two arms of the angle test](shape-order.md). Thus the tie perturbations, collision path and double reversals all carry over.

## Above the boundary

For $\alpha>2$ **every** prescribed ranking and mass triple admits an open set of binary first events. In particular no mass test ensures a regular lineup. The strict shortest-side comparison still holds until the end of the open noncollinear interval under its mass condition. Here is the power-law specialization of [Plato machine, §3](https://www.alphaxiv.org/abs/2612.first-syzygies-common-force-law).

Put $r=|u|=|A-B|$, $r(0)=\epsilon$, $1<|w(0)|<1.1$, with angle from $u$ to $w$ in $(\pi/5,\pi/3)$. This gives $a>b>c$ for small $\epsilon$. While $r$ decreases and $t\le t_0=L\epsilon^{1+\alpha/2}$ for fixed large $L$, bounded outer acceleration keeps the two outer distances away from zero by a first-exit estimate. The tidal acceleration is $O(r)$, so $|K|\le C\epsilon^2t_0$ and

$
\ddot r=-M r^{-1-\alpha}+K^2/r^3+O(r)\le-\tfrac12 M r^{-1-\alpha}.
$

Indeed the centrifugal term relative to the attraction is $O(\epsilon^4t_0^2r^{\alpha-2})$. Thus $-\dot r\ge\sqrt{M(r^{-\alpha}-\epsilon^{-\alpha})/\alpha}$, giving descent to zero in time at most $C_\alpha\epsilon^{1+\alpha/2}<t_0$ if no lineup intervenes. The inner rotation is bounded by

$
C\epsilon^2t_0\,\epsilon^{\alpha/2-1}
\int_0^1\frac{ds}{s^2\sqrt{s^{-\alpha}-1}}=o(1).
$

The integral converges exactly for $\alpha>2$. Outer rotation is also $o(1)$, ruling out an earlier lineup. Thus $c(T)=0$ and $a(T)=b(T)>0$ even for equal masses. Relabel to prescribe the ranking.

## Four or more bodies

Even equal masses cannot guarantee that every edge keeps its rank until a simplex first flattens. In $\mathbb R^{n-1}$, $n\ge4$, extend the first tie above by adding bodies

$$
D_j=A+z_j e_j,\qquad j=3,\ldots,n-1,
$$

where $e_j$ are distinct coordinate directions perpendicular to the triangle and $z_j>0$. Take all masses one and $d\ne r$. Each new body contributes to $\ddot f(0)$ exactly

$$
r^2\left[\phi\!\left(\sqrt{d^2+z_j^2}\right)
-\phi\!\left(\sqrt{r^2+z_j^2}\right)\right].
$$

Indeed its contribution to $\ddot u$ has zero component along $v$, and its contribution to $\ddot v$ along $u$ gives this difference. The original three masses contribute zero. All added terms have the same nonzero sign. Choose the heights successively large enough that all new edge lengths exceed the previous ones. Their squared lengths are $z_j^2$ plus the distinct offsets $0,r^2,d^2,z_3^2,\ldots,z_{j-1}^2$. For four bodies $r=h=1$ and $z_3=2$ suffice.

**Shortest edge.** Take $h<\sqrt3\,r/2$ so $d<r$. Then the sole tie is for globally shortest. For example take $r=1$, $h=1/2$ and $z_j=2^{j-2}$.

**Longest edge.** Instead set $r=h=1$ and $D_j=(1/4,0)+z_j e_j$ with $z_j=2^{-j}$ for $3\le j\le n-1$. Here the planar coordinates are embedded with zero extra components. The squared distances from $D_j$ to $A,B,C$ are respectively $1/16,9/16,17/16$ plus $z_j^2$. All are below $d^2=5/4$. The new mutual squared distances $z_i^2+z_j^2$ are below $1/16$ and distinct by binary expansion. Thus the sole tie is for globally longest. Direct differentiation of $2u\cdot v$ gives the contribution of each $D_j$,

$
\tfrac12\phi(|CD_j|)+\tfrac14\phi(|AD_j|)-\tfrac34\phi(|BD_j|)>0,
$

since $|BD_j|^2/|AD_j|^2>3$ and $\alpha>0$.

In either construction, move $C$ horizontally by $\varepsilon$ of the sign opposite to $\ddot f(0)$. This splits the sole tie since $f(0)=2r\varepsilon$. At any sufficiently small fixed positive time the unperturbed $f$ has the opposite sign, which persists for small enough $|\varepsilon|$. The simplex retains nonzero volume throughout this short interval. Thus even a strictly ranked simplex can suffer an edge reversal arbitrarily soon, before any flattening. [Cartesian checks](../scripts/test_pair_extremes.py) exercise both constructions.
