# A collision between two predictions

[Run the drop](https://hendler.github.io/threebody/#lineup) · [Mass proof](side-order.md) · [Angle and two reversals](shape-order.md) · [Python](../scripts/first_lineup.py) · [Independent check](../scripts/test_pair_lineup.py)

Release $A=(1/2,0)$, $B=(-1/2,0)$, $C=(x,1.2)$ with masses $(4,1,1)$ and $G=1$. All velocities are zero. For $0<x\le 1/2$ we have $a=BC>b=CA>c=AB=1$. At the first lineup $T$ the two closest bodies can be extremely close.

| Offset $x$ | Simulated $T$ | Simulated $AB(T)$ | Middle | Longest side in sampled frames |
|---:|---:|---:|---|---|
| 0.020 | 0.4798503 | 0.000008477 | B | BC → AC |
| 0.050 | 0.4798576 | 0.000008197 | A | BC → AC → BC |
| 0.300 | 0.4826941 | 0.002350297 | A | BC |

## What follows without integrating

* For the whole family $m_B=m_C$, so [AB stays strictly shortest](side-order.md#theorem).
* At $x=0$ we have $a=b>c$. The [initial acceleration at the tie](side-order.md#why-neither-mass-threshold-can-be-weakened) makes $b$ longer. The first lineup has B in the middle.
* At $x=0.3$ we have $a^2-b^2=0.6$ and $a^2-c^2=1.08$. As $b^2=1.48$, both meet the [mass-weighted test](side-order.md#a-shape-test-when-the-mass-test-fails). A is in the middle. Both tests still hold for $0.3<x\le0.5$.
* The endpoint difference $a(T)-b(T)$ is continuous. Somewhere in $(0,0.3)$ it vanishes. Since $c(T)$ is strictly shortest and the triangle is collinear, **A and B must collide there**. Neither an equilateral endpoint nor a triple collision can have a strictly shortest side.

The [interval calculation](lineup-certificate.md) narrows this to a bracket of width $10^{-11}$ and proves uniqueness **inside that bracket**. It also bounds the separation at the first lineup on each side of the collision.

## Why slow the clock?

The slider controls the initial offset. The animation and the magnifier both follow one Newtonian solution in its original plane, with rotatable viewing direction. The magnifier keeps AB at constant screen length and points up from the pair midpoint toward C. The distance label uses physical model units. At a regular lineup, the upper dot is between the other two bodies.

Use a [Levi-Civita change of variables](https://arxiv.org/abs/1202.0972) for AB. Identify the plane with the complex numbers. Set $M=m_A+m_B$, $u=A-B=w^2$, $y=C-(m_A A+m_B B)/M$, $r=|u|=|w|^2$ and $dt/ds=r$. A dot denotes physical time and a prime denotes the slower playback clock's integration variable $s$. Set $F(z)=z/|z|^3$, $f_A=F(y-m_Bu/M)$ and $f_B=F(y+m_Au/M)$. The tidal acceleration is $f=m_C(f_A-f_B)$. The equations $\ddot u=-Mu/r^3+f$ and $\ddot y=-(1+m_C/M)(m_A f_A+m_B f_B)$ give

$$
\begin{aligned}
p=w',\quad v=\dot y,\quad e&=\tfrac12|\dot u|^2-M/r,\\
p'&=(ew+r\bar w f)/2,\qquad
e'=2\operatorname{Re}(\overline{wp} f),\\
y'&=r v,\qquad v'=r\ddot y,\qquad t'=r .
\end{aligned}
$$

Indeed $\dot u=2p/\bar w$ and $2|p|^2=M+re$. Differentiating cancels the singular force. The remaining denominators involve only distances to C. We stop at the first lineup. No force is softened.

The signed area is proportional to $\operatorname{Im}(\bar u y)$. In the upper-half-plane chart let $P+iQ=w\sqrt{\bar y}$. Then $\operatorname{Im}(\bar u y)=-2PQ$. Initially $P>0$ and $Q<0$. The solver checks the signs of the two factors separately to resolve a close pair of roots. The browser uses a fourth-order Runge–Kutta step of $1/128$ in $s$ and bisects the final step. Playback uses an additional cubic easing in $s$ near the endpoint. The time label is physical time $t$.

## Numerical checks

Run `python3 -B scripts/first_lineup.py --steps 256`. Bisection in the input offset gives the following estimates of one change of middle body.

| Steps per unit $s$ | Offset |
|---:|---:|
| 64 | 0.033548790357 |
| 128 | 0.033548790571 |
| 256 | 0.033548790584 |

The tests also use a separate fourth-order Hermite solver in Cartesian coordinates and physical time. They compare first lineups, including launches $10^{-5}$ to either side of the estimated transition, and check energy and angular momentum. The fixed steps and sampled lead changes are numerical diagnostics. Refinement alone does not prove existence, precision or uniqueness.
