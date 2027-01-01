# Which triangles keep their longest side for every choice of masses?

Release three positive masses from rest and write
$a=|B-C|>b=|C-A|>c=|A-B|$. Let $T$ be the first lineup, counting a
collision as a lineup. Use Newtonian gravity or the same power laws
$\phi(s)=s^{-(\alpha+2)}$, $0<\alpha\le2$, as in the [mass test](side-order.md).

**Fix the triangle and vary the masses.** The following are equivalent.

* For every choice of masses, $a$ stays strictly longest through $T$ and
  the three bodies are distinct at $T$.
* The angle at $A$ is right or obtuse, so $a^2\ge b^2+c^2$.

In that case **$A$ ends up in the middle**. For an acute triangle we prove
that some masses make $a$ lose first place **before** the lineup. Losing
the lead alone does not determine who finishes in the middle.

## The largest angle opens

Put $u=B-A$, $v=C-A$ and choose orientation so $J=u\times v>0$ until $T$.
The cross product here is the signed planar determinant. While $a$ is
longest, subtracting the accelerations gives

$$
\begin{aligned}
\frac{d}{dt}(u\times\dot u)&=m_C J[\phi(a)-\phi(b)]<0,\\
\frac{d}{dt}(v\times\dot v)&=m_B J[\phi(c)-\phi(a)]>0.
\end{aligned}
$$

Both quantities start at zero. The interior angle
$\theta=\arg v-\arg u\in(0,\pi)$ therefore satisfies

$$
\dot\theta=\frac{v\times\dot v}{b^2}-\frac{u\times\dot u}{c^2}>0
$$

at positive times as long as $a$ has led since release. If
$\theta(0)\ge\pi/2$, a first tie is impossible in a noncollinear triangle.
The [critical case](side-order.md#at-the-inverse-square-potential) and the [endpoint estimates](side-order.md#why-the-endpoint-counts) give finite
$T$ and keep both $u$ and $v$ nonzero there, since each torque has a fixed
strict sign. Their limiting angle must be $\pi$. Thus $a(T)=b(T)+c(T)$.
The two torque signs themselves use only strict decrease of the common
force coefficient.

## Why the right angle is sharp

Suppose $\cos\theta(0)>0$. Take $m_A=1$ and let $m_B=m_C$ tend to zero.
In the limiting equations $A$ is fixed. The other two bodies fall radially
toward $A$ along their initial rays. Each radius satisfies
$\ddot r=-r^{-(\alpha+1)}$ from rest. Scaling $r$ by its starting value
$r_0$ scales the fall time by $r_0^{1+\alpha/2}$, so $c$ reaches zero
while $b$ is still positive.

Choose a time strictly before this collapse when $c<2b\cos\theta(0)$. Then

$$
a^2-b^2=c(c-2b\cos\theta(0))<0.
$$

The area and all separations have positive minima on the closed interval
up to that time. Continuous dependence gives the same strict reversal
without a lineup for sufficiently small **positive** $m_B=m_C$.

No fixed scalene shape protects the **entire** ranking for every mass
choice. Instead make $C$ the dominant mass. In the radial limit $b$
collapses while $a$ is still positive and $c$ tends to that same positive
value. Thus $c>b$ already occurs before collapse, and the same continuity
argument applies.

## The longest side can lose and regain the lead

**For every $m_A>m_B$ and every $m_C>0$, an open set of triangles has at
least two rank changes and still finishes with $A$ in the middle.**

Fix any $h>1$ and put $A=(1/2,0)$, $B=(-1/2,0)$ and $C=(x,h)$ for
$0\le x\le 1/2$. Every $x>0$ here gives $a>b>c$ at release. For each
start let

$$
g(x,s)=(a-\max\{b,c\})\big|_{t=sT(x)},\qquad
L(x)=\min_{0\le s\le1}g(x,s).
$$

The [endpoint continuity argument](side-order.md#why-neither-mass-threshold-can-be-weakened)
gives joint continuity of $g$ even at $s=1$, so $L$ is continuous. At
$x=0$ the initial tie immediately breaks in favor of $b$, hence $L(0)<0$.
At $x=1/2$ the right-angle theorem gives $L(1/2)>0$.

Let $x_*$ be the supremum of the offsets with $L(x)<0$. Then
$0<x_*<1/2$ and $L(x_*)=0$. At this boundary $a$ never trails. The two
torque inequalities above are strict initially and weak thereafter, so
the angular momenta retain opposite strict signs after release. The same
endpoint estimate keeps both arms nonzero and their increasing angle ends
at $\pi$. Thus $g(x_*,1)>0$. The tie occurs in the interior, where the
tied difference has a minimum with zero derivative.

Arbitrarily near $x_*$ there are starts with $L(x)<0$ and $g(x,1)>0$.
The lead changes hands at least twice by continuity. These strict signs
persist under small changes of the initial triangle.

For example, the [Newtonian solver](../scripts/first_lineup.py) with
$(m_A,m_B,m_C)=(4,1,1)$, $h=1.2$ and $x=0.05$ gives $a-b$ about
$+0.03844$ at release, $-0.02600$ at $t\approx0.44174$ and
$+0.00000820$ at the first lineup, $T\approx0.47986$.
These are numerical samples. The existence proof above uses no integration
of a sample orbit.
