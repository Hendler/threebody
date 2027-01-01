# A unique collision between two decimal offsets

Drop masses $(4,1,1)$ from rest at $A=(1/2,0)$, $B=(-1/2,0)$ and
$C=(x,6/5)$ under Newtonian gravity with $G=1$. There is **exactly one**
offset $x_*$ in the following interval for which A and B collide at the
first lineup,

$$
\boxed{0.03354879058 < x_* < 0.03354879059.}
$$

The bracket has width $10^{-11}$. Uniqueness is local to this bracket.
The [wider-window check and gap formula](lineup-shortcut.md) extend this first-lineup result. Neither calculation classifies collisions after the first lineup.

There is also a sharp change in the **separation at the first lineup**.
Write $\delta=x-x_*$ and let $T$ be the first lineup time for offset $x$.
For every other $x$ in the closed bracket the following bounds hold.

| Side of the collision | First middle body | Separation at that instant |
|---|---|---|
| $\delta<0$ | B | $0.0456\,\delta^2 < AB(T) < 0.0464\,\delta^2$ |
| $\delta>0$ | A | $0.0297\,\delta^2 < AB(T) < 0.0302\,\delta^2$ |

Halving a sufficiently small offset error on the same side reduces the
separation to about one quarter. The unequal coefficients give a stringent
test of a close-encounter solver. The distance here is evaluated when the
three positions first become collinear. A minimum over time would be a
different observable.

Run the [integer interval checker](../scripts/certify_lineup.py) from the
repository root with `python3 -B scripts/certify_lineup.py`. The paper build
runs the same check. It uses only the Python standard library. The proof
combines two integrations at exact decimal inputs with one integration
covering **every** offset in the bracket.

| Exact initial offset | First middle body | Taylor steps tried, including subdivisions |
| --- | --- | ---: |
| 0.03354879058 | B | 118 |
| 0.03354879059 | A | 115 |

The [review in issue 3](https://github.com/Hendler/threebody/issues/3)
suggested propagating first variations through the regularized collision.
The argument below encloses the entire event region and proves injectivity
there. In particular, a nonzero determinant at a single solution would
give only a local inverse, insufficient to exclude a second solution.

## Equations checked

Represent positions by complex numbers and put
$u=A-B=w^2$, $r=|w|^2$, $y=C-(4A+B)/5$. Take $dt/ds=r$,
$p=dw/ds$, $v=dy/dt$ and $D(z)=z/|z|^3$. Define

$$
F_A=D(y-u/5),\qquad F_B=D(y+4u/5),\qquad F=F_A-F_B.
$$

Using primes for derivatives in $s$, the Levi-Civita equations are

$$
\begin{aligned}
w'&=p,&2p'&=e w+r\bar w F,&e'&=2\operatorname{Re}(\overline{wp}F),\\
y'&=r v,&v'&=-6r(4F_A+F_B)/5.
\end{aligned}
$$

Initially $w=1$, $p=v=0$, $e=-5$, $y=x-3/10+6i/5$. Differentiation gives
$(2|p|^2-er)'=0$, so $2|p|^2-er=5$. Where $w\ne0$, substituting into
$du/dt=2p/\bar w$ gives $d^2u/dt^2=F-5u/r^3$. These and the equation for
$v$ are exactly the Newtonian relative accelerations. See the
[derivation](lineup-lab.md#why-slow-the-clock).

The equations in $s$ remain analytic at $w=0$ as long as the distances
from C are positive. We use this regularized flow across the event to
enclose derivatives. The physical argument ends at the first lineup.
Physical time increases strictly up to that event because $r>0$ beforehand.

## Recognizing the first lineup

Write $w=a_0+ib_0$, $y=X+iY$. The checker verifies $Y>0$. With
$d=|y|-X>0$, let $f=a_0Y+b_0d$, $g=a_0d-b_0Y$. Direct multiplication gives

$$
fg=d\operatorname{Im}(\bar u y),\qquad
f^2-g^2=2d\operatorname{Re}(\bar u y).
$$

Both factors start positive. Collinearity first occurs when one or both
reach zero. A simultaneous zero is equivalent to $w=0$ because
$Y^2+d^2>0$. At an ordinary lineup with $r<Y\le |y|$, C lies beyond
the inner pair. A zero of $g$ makes $u$ point toward C, putting A in the
middle. A zero of $f$ puts B in the middle.

At each bracket endpoint, both factors stay strictly positive throughout
every accepted step before the last. On the final step one stays strictly
positive and the other ends strictly negative. The code also checks
$r<Y$ throughout this last step. This proves the two endpoint labels.

## One time interval for every offset

Let $I=[0.03354879058,0.03354879059]$. Start the flow with $x$ ranging
over all of $I$. Append the nine derivatives in $x$ at fixed $s$ to
the nine real state variables $z$. Only the derivative of $X(0)$ is one,
all others are zero. If $z'=L(z)$, the variation satisfies
$z_x'=DL(z)z_x$. The `Variation` class differentiates the same right hand
side by the sum, product and chain rules.

With steps of length $1/128$, the checker proves $f,g>0$ throughout
the first 124 steps. On the next step, over the entire rectangle

$$
\mathcal R=[124/128,125/128]\times I
$$

it proves $r<Y$ and $f_s,g_s<-1$ by differentiating the displayed factors,
using $d_s=(X X_s+Y Y_s)/|y|-X_s$. Both factors are strictly negative
at the final time. Hence both have a single zero time in this slab for
each $x$. These times vary continuously in $x$ by strict monotonicity
and continuity, including at a simultaneous zero.

The earlier of these two times is the first lineup. Their ordering
reverses at the two endpoints as proved above. By the intermediate value
theorem there is an offset inside $I$ where they coincide, giving an AB
collision. All possible first collisions in $I$ occur in $\mathcal R$.

An independent existence argument uses the [shortest-side theorem](side-order.md).
Here $m_B=m_C$ and $BC>AC>AB$ at release, so $AB$ stays strictly shortest.
The continuous endpoint difference $BC(T)-AC(T)$ changes sign. Equality of
the longer two sides at a collinear endpoint forces $AB(T)=0$.

## Why the collision is unique

Enclose the four entries of the Jacobian of $W=(a_0,b_0)$ on $\mathcal R$
in independent intervals,

$$
J=\frac{\partial W}{\partial (s,x)}
=\begin{pmatrix}
\operatorname{Re}p & \partial_x a_0\\
\operatorname{Im}p & \partial_x b_0
\end{pmatrix}.
$$

Taking the determinant by interval arithmetic proves
$-0.214<\det M<-0.212$ for **every** matrix $M$ in the resulting
entrywise box. For any two points $P,Q\in\mathcal R$,

$$
W(Q)-W(P)=\overline J(Q-P),\qquad
\overline J=\int_0^1 J(P+t(Q-P))\,dt.
$$

The rectangle contains the entire segment. Its average Jacobian belongs
to the same entrywise box and is therefore invertible. This proves
injectivity on $\mathcal R$, hence exactly one zero of $W$ there.
The distinction between enclosing all four entries and averaging a
pointwise determinant is essential.

## Why the separation is quadratic

Take $P=(s_*,x_*)$ at the collision and $Q=(s,x)$ at any other first
lineup in the bracket. Write $P_1$ for the **first column** of
$\overline J$ as a real vector and $D_*=\det\overline J$. Then

$$
\det(P_1,W(Q))=D_*\,\delta.
$$

At $Q$, the still-positive factor selects the sign of the ray.
If $f=0$ then $W(Q)$ is a positive multiple of $e_B=(d,-Y)$.
If $g=0$ it is a positive multiple of $e_A=(Y,d)$.
Using independent interval bounds for the column and the endpoint,
the checker proves
$\det(P_1,e_B)>0$ and $\det(P_1,e_A)<0$. Since $D_*<0$,
the B ray occurs for $\delta<0$ and the A ray for $\delta>0$.
For either ray $e$,

$$
AB(T)=|W(Q)|^2
=\frac{D_*^2 (Y^2+d^2)}{\det(P_1,e)^2}\,\delta^2.
$$

The same interval ranges bound the two fractions as in the opening table.
This calculation needs no differentiability of the first physical event
time across the collision.

## Why the intervals enclose the exact solution

All endpoints are integers in units of $2^{-128}$. Products take the
extremes of the four corner products. Divisions round outward and require
a positive denominator. Integer square roots round down at the lower end
and add one unit at the upper end. Decimal inputs enter as integer ratios.

For a step $h$ and starting box $S$, the code forms
$B=S+[0,h]L(S)+[-h,h]$ componentwise and verifies
$S+[0,h]L(B)\subset\operatorname{int} B$. In evaluating $L(B)$ it proves
both outer distances positive. A first exit from $B$ contradicts the
integral equation, so the solution exists and stays there throughout.
The same check covers the augmented 18-dimensional system.

The code obtains normalized derivatives by matching powers in the ODE.
For $z=R^{-m/2}$ with $R$ a squared distance, $2Rz'=-mR'z$ gives

$$
z_n=\frac{\sum_{k=1}^n[-2n+(2-m)k]R_k z_{n-k}}{2nR_0}
\quad(n\ge 1).
$$

The force uses $m=3$. Its offset derivative uses
$\partial_x R^{-3/2}=-(3/2)R^{-5/2}\partial_x R$, also requiring $m=5$.
For order $N$, Taylor coefficients through $N-1$ are enclosed at $S$ and
the order-$N$ remainder coefficient at $B$. Taylor's theorem applies
componentwise. Horner evaluation on $[0,h]$ encloses the whole step and
evaluation at $h$ encloses the next start. The endpoint checks use
$N=13$ and initial step $1/64$, halving unresolved event steps.
The bracket-wide calculation needs only $N=7$ with fixed step $1/128$
because its sign and determinant bounds have ample clearance.

A failed domain, inclusion, sign or iteration check stops the calculation.
The certificate depends on the mathematical argument and the integer
checker. Floating-point trajectories and the browser display play no role.
