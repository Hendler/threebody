# A collision between two decimal offsets

Drop masses $(4,1,1)$ from rest at $A=(1/2,0)$, $B=(-1/2,0)$ and
$C=(x,6/5)$ under Newtonian gravity with $G=1$. There is **at least one**
offset

$$
\boxed{0.03354879058 < x < 0.03354879059}
$$

at which $A$ and $B$ collide at the first lineup. The bracket has width
$10^{-11}$. We do not establish uniqueness or identify a particular
decimal as the collision.

Run the [integer interval checker](../scripts/certify_lineup.py)
from the repository root with `python3 -B scripts/certify_lineup.py`.
The paper build runs the same check. It uses only the Python standard library. A successful run verifies both
regular endpoints.

| Exact initial offset | First middle body | Taylor steps tried, including subdivisions |
| --- | --- | ---: |
| 0.03354879058 | B | 118 |
| 0.03354879059 | A | 115 |

Between these offsets $a=BC>b=AC>c=AB$ at release. Since $m_B=m_C$,
the [shortest-side theorem](side-order.md) gives $c(T)<\min(a(T),b(T))$
at the first lineup $T$ throughout the interval. The continuous endpoint
difference $a(T)-b(T)$ is negative at the left and positive at the right.
At a zero, collinearity and $a(T)=b(T)>c(T)$ force $c(T)=0$. This step
uses the theorem, including continuity at collisions. The checker only
needs the two regular trajectories.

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
$v$ are exactly the Newtonian relative accelerations. The physical clock
increases up to and including both certified events.

## Recognizing the first lineup

Write $w=a_0+ib_0$, $y=X+iY$. The checker verifies $Y>0$. With
$d=|y|-X>0$, let $f=a_0Y+b_0d$, $g=a_0d-b_0Y$. Direct multiplication gives

$$
fg=d\operatorname{Im}(\bar u y),\qquad
f^2-g^2=2d\operatorname{Re}(\bar u y).
$$

Both factors start positive. For every accepted step before the last,
both stay strictly positive throughout. On the final step one stays
strictly positive and the other ends strictly negative. Thus the first
zero is reached with $w\ne0$. The checker also verifies $r<Y$ throughout
this step. Hence $C$ lies beyond the inner pair at collinearity.
A zero of $g$ makes $u$ point toward $C$, putting $A$ in the middle.
A zero of $f$ puts $B$ in the middle.

## Why the intervals enclose the exact solution

All endpoints are integers in units of $2^{-128}$. Products take the
extremes of the four corner products. Divisions round outward and require
a positive denominator. Integer square roots round down at the lower end
and add one unit at the upper end. Decimal inputs enter as integer ratios.

For a step $h$ and starting box $S$, write $L$ for the regularized vector
field. The code forms $B=S+[0,h]L(S)+[-h,h]$ componentwise and verifies
$S+[0,h]L(B)\subset\operatorname{int} B$. In evaluating $L(B)$ it proves
both outer distances positive. A first exit from $B$ contradicts the
integral equation, so the solution exists and stays there throughout.

The code obtains normalized derivatives by matching powers in the ODE.
For an inverse cube $z=R^{-3/2}$ with $R$ a squared distance, the
recurrence comes from $2Rz'=-3R'z$. Orders 0 through 12 are enclosed at
$S$ and the order-13 Taylor remainder coefficient at $B$. Taylor's
theorem applies componentwise. Horner evaluation on $[0,h]$ encloses the
whole step and evaluation at $h$ encloses the next start. The initial
step is $1/64$. An unresolved event step is retried at half size.
Failure of a domain, inclusion or iteration check stops the calculation.
The argument depends on the checker and the mathematical derivation and
has no dependency on floating-point trajectories or the browser display.
