# What a radial push measures

[Sampling theorem](four-readings.md) · [Simulation](https://hendler.github.io/threebody/#spin) · [Reference code](../scripts/spin_probe.py) · [Perfect range example](../scripts/perfect_spin.py)

## Mechanics

At a noncollinear triangle write $P=B-A=\rho e$ and $Q=C-A=\ell f$, with $e,f$ unit vectors. Set $n=(f-e\cos\theta)/\sin\theta$ for $\theta=\angle BAC$. The target is $\omega=n\cdot e'$ at zero. This is positive if the instantaneous motion of $e$ points toward $f$.

Give B the velocity increment $kP$. Positions are continuous, $\rho'$ jumps by $k\rho$ and $e'$ is continuous. Denote a right limit minus a left limit by brackets. Assume the change in the ordinary relative acceleration of $P$ is radial, and the second derivative of the direction $f$ is continuous. These conditions hold for Newtonian gravity away from collisions, continuous position fields and scalar drag on the kicked velocity. The product rule gives

$$
[P'']=[\rho'']e+2k\rho e'+\rho[e''].
$$

Projection on $n$ removes both radial terms. Twice differentiating $e\cdot f=\cos\theta$ and using $e\cdot[e'']=0$ now gives

$$
[\theta'']=-n\cdot[e'']=2k\omega.
$$

That jump is the signal. A velocity-dependent force that changes transversely at the impulse could contaminate it. For a finite push, use the cumulative fraction $H(t)$ of fractional acceleration delivered so far. The [measurement theorem](four-readings.md) requires a bound on the rate of change of $r=\theta''-2k\omega H$ over the measurement interval. This bound accounts for the motion during the push. It is not automatic for an arbitrary external force.

## The two ordinary simulations

The Python and browser solvers use $G=1$, masses $1/3$ and dimensionless units. At the **start** of the push, set

$$
A=(-1/2,-\sqrt3/6),\quad B=(1/2,-\sqrt3/6),\quad C=(0,\sqrt3/3),
\qquad v_i=\pm(-z_i,x_i).
$$

Each run uses one sign. The plane coordinates are $(x,z)$. Without a push or air these are the two rigidly rotating unit equilateral solutions. Gravity supplies exactly the centripetal acceleration $-X_i$. For a finite push the target rate is evaluated at the midpoint, so it need not be exactly $\pm1$.

Wind mode adds $\gamma_i((0.32+0.15z_i,0)-v_i)$ and an upwards acceleration $\ell_i(1.2+0.1x_i-0.2z_i)$, with $\gamma=(0.10,0.16,0.08)$ and $\ell=(0.020,0.015,0.030)$. This is a prescribed temperature anomaly and calibrated linear response. There is no heat transport, turbulence or feedback from the bodies into the air. The [general model](forecast.md) also accepts bias and other disturbances.

For a finite pulse, B receives the additional acceleration $kp(t)P(t)$. With half-width $\delta$ the two profiles inside $[-\delta,\delta]$ are $1/(2\delta)$ and $(1-|t|/\delta)/\delta$. Both vanish outside. They integrate to one. A finite pulse tracks the moving ray, so its net velocity increment generally differs from $kP(0)$.

Each integrator splits at force discontinuities and at the apex of a triangular pulse. Python integrates three coordinates per body and reads $\theta$ from the three lengths by the cosine rule. The browser independently integrates the plane and uses the cross and dot products of the rays. Both evaluate the four readings separately from the animated paths. The table uses the true simulated angles, with a worst-case allowance for errors. It does not inject random noise. The plots outside the short measurement window are illustrations.

## Checking the residual limit in both environments

Here is a conservative bound over $|t|\le0.05$, $0\le k\le1.5$, for an impulse or any even unimodal pulse supported within $\delta\le0.012$. The constants are bounds on the exact differential equations. They are independent of time step. Rounding and numerical integration require separate checks.

**State bounds.** Start with trial bounds $|X_i|\le1$, $|v_i|\le2.5$, and all sides in $[0.84,1.2]$. Up to any first exit, ordinary acceleration of one body is bounded by

$$
\frac{2}{3(0.84)^2}+0.16(0.32+0.15+2.5)+0.03(1.2+0.1+0.2)<1.6.
$$

The elapsed time from the start of a finite push is at most 0.062 in either direction. The accumulated displacement from the push is bounded by $1.5\cdot1.2\cdot0.05$. Indeed $\int (t-z)_+p(z)\,dz$ increases to 0.05 at the end of the window since the mean push time is zero. Backward from the start there is no thrust. Hence

* $|v_i|\le0.58+1.6(0.062)+1.5(1.2)<2.5$.
* Individual displacement is at most $0.58(0.062)+0.8(0.062)^2+1.5(1.2)(0.05)<0.13$.
* Each edge vector changes by at most $0.062+1.6(0.062)^2+1.5(1.2)(0.05)<0.16$.

These strict bounds prevent an exit. They also prevent collinearity. During the push the change of $P$ is at most $0.024+1.6(0.024)^2+1.5(1.2)(0.012)<0.047$. Thus the push contribution to $P'$ differs from $kH(t)P(-\delta)$ by less than 0.071. The initial edge velocity is perpendicular to that vector. Consequently $|P'|\le\sqrt{1+1.5^2}+3.2(0.062)+0.071<2.1$, $|Q'|\le1+3.2(0.062)<1.21$, and every edge speed is below 2.8.

At an impulse the same argument applies with elapsed time 0.05. A side changes by at most $2.5(0.05)+1.6(0.05)^2<0.15$. Orthogonality gives $|P'|<2$ and $|Q'|<1.2$. Every edge speed is below 2.7.

**Ordinary force derivatives.** Let $D$ be the separation lower bound and $V$ the edge speed cap. The derivative of $x/|x|^3$ has operator norm $2/|x|^3$. Except for the term $-\gamma_B kpP$ from differentiating drag, the derivative of a body's ordinary acceleration is bounded by

$$
\frac{4V}{3D^3}+0.16(0.15\cdot2.5+1.6)+0.03(0.3)(2.5).
$$

This is below 6.7 with air or vacuum ($D=0.84,V=2.8$) and 6.3 at an impulse ($D=0.85,V=2.7$) on each smooth side. Double these numbers for the relative derivative bound $J$.

**Angular derivatives.** Regard planar vectors as complex numbers. Put $W=P'/P$ and let $F$ be the ordinary relative acceleration. Then $W'=F/P+kp-W^2$. In particular $\omega(t)=\operatorname{Im}W(t)$ and

$$
(\arg P)'''=\operatorname{Im}(F'/P-3WF/P+2W^3)-2kp(t)\omega(t).
$$

The excluded drag term is real after division by $P$. For $Q$ use the same identity without the push. Subtracting gives the derivative of $\theta''$, and removing $2k\omega(0)H$ leaves a term $2kp(t)(\omega(t)-\omega(0))$. For an even unimodal density, $2|t|p(t)\le1$. Also $|\omega'|\le3.2/D+(|P'|/D)^2$.

Writing $U,V_Q$ for the speed bounds on $P,Q$, the total bound is therefore

$$
\frac{2J}{D}+\frac{3(3.2)(U+V_Q)}{D^2}+
\frac{2(U^3+V_Q^3)}{D^3}
+\mathbf 1_{\rm finite}\,k\left(\frac{3.2}{D}+\frac{U^2}{D^2}\right).
$$

| Push | $D$ | $U$ | $V_Q$ | $J$ | Bound below | Demo $M$ |
|---|---:|---:|---:|---:|---:|---:|
| Instant | 0.85 | 2 | 1.2 | 12.6 | 104 | 108 |
| Finite | 0.84 | 2.1 | 1.21 | 13.4 | 130 | 144 |

At finite switching times a radial acceleration step leaves $\theta''$ continuous. At an impulse the jump identity makes $r$ continuous. The piecewise derivative bounds thus imply the asserted Lipschitz bounds. These constants are convenient conservative choices. Minimax optimality is for all angular histories satisfying the chosen cap, a larger class than the two displayed environments.

## A distance sensor in place of an angle sensor

The cap $\epsilon$ is on the **angle** in radians. For these initial conditions an error of at most $e\le0.01$ on each raw length safely implies $\epsilon=10e$. Along the segment from exact to measured lengths, all three sides $x,y,z$ stay in $[0.83,1.21]$. Take $z$ opposite A. From $1-\cos\theta=(z^2-(x-y)^2)/(2xy)$ we get $-0.064<\cos\theta<0.815$ and $\sin\theta>0.57$. Each partial derivative of $\theta$ with respect to a side has magnitude at most $z/(xy\sin\theta)$ by the cosine rule. The sum is at most $3(1.21)/(0.83^2\cdot0.57)<10$. This conversion is conservative and is specific to this well-conditioned geometry. Near a straight line, angular errors can be much larger.

## Can a real trajectory attain the lower bound?

Yes, if the class permits arbitrary continuous background accelerations. This construction demonstrates the scope of the lower bound. It does not imply that wind in the demo produces the worst case.

Fix A at the origin. Choose $B(0)=(1,0)$ and $B'(0)=(0,\omega)$ just before an impulse. Take $B=(1+kt_+,\omega t)$ for the impulse. For a finite push solve $B''=kp(t)B$ from those data at the midpoint, continuing on tangent lines beyond the support. The first component stays at least one by convexity in both time directions. For a rectangle, inside the pulse this gives $B=(\cosh(\sqrt\lambda t),\omega\sinh(\sqrt\lambda t)/\sqrt\lambda)$ with $\lambda=k/(2\delta)$.

Write $\alpha=\arg B$. Set $C=(\cos(\alpha+\theta),\sin(\alpha+\theta))$ for either extremal angle history in the [sampling proof](four-readings.md). Now $\alpha'(0)=\omega$. A finite radial acceleration has no transverse step. At an impulse the jump in $\alpha''$ cancels that in $\theta''$, so $C''$ is continuous. Subtracting gravity and the prescribed push from the desired accelerations produces continuous inputs to the Newtonian equations. For a continuous tent profile the reference code uses the equivalent simpler choice $B=(1,\omega t)$ with a continuous compensating input on B.

## Even perfect distances can fail

For a full-width $2\delta$ rectangle set $\Omega=M\delta/k$. In the second animation choose $\omega=\pm\Omega$, hold A fixed at the origin and put

$$
B=\rho(t)(\cos\omega t,\sin\omega t),\qquad C=(-\sin\omega t,\cos\omega t).
$$

Take $\rho=1$ before $-\delta$, then $\rho=\cosh(\sqrt{\lambda}(t+\delta))$ during the push, then extend along its tangent. This solves $\rho''=kp(t)\rho$. The three lengths are $\rho,1,\sqrt{1+\rho^2}$ in either run. The angle is always $\pi/2$, so $r=-2k\omega H$ has slope bounded by $M$ with equality during the push.

One shared controller works for **both signs**. Cancel mutual gravity, hold A fixed, and with $\beta=B\cdot B'/|B|^2$ use

$$
C''=-\Omega^2 C,\qquad
B''=-\Omega^2 B+2\beta(B'-\beta B)+kp(t)B.
$$

The ordinary controller is continuous. Only the specified pulse switches. The same construction works for other bounded nonnegative profiles with $\Omega=M/(2k\|p\|_\infty)$ and $\rho$ obtained by integration. In the animation $k=1$, $2\delta=0.020$, $M=144$ and $\Omega=1.44$. The browser uses the exact paths. `python3 -B scripts/perfect_spin.py` integrates the feedback equations independently.

## The missing bit and larger systems

In the [passive three-body problem](pair-motion.md) with exact Newtonian data, the ambiguous scalar is $b=P\cdot Q'-Q\cdot P'$. Since $Q\cdot P'=(\rho'/\rho)P\cdot Q+\rho\ell\sin\theta\,\omega$,

$$
b=(P\cdot Q)'-2(\rho'/\rho)P\cdot Q-2\rho\ell\sin\theta\,\omega.
$$

An exact spin measurement selects the scalar. A noisy interval selects one candidate only if the other is excluded. A yes-or-no answer can resolve the choice **after** a large collection of measurements. One bit does not specify an orbit by itself.

For a configuration spanning 3D, choose three independent rays from A to B, C and D. Give B and C distinct nonzero radial kicks, and D none. For each pair of rays write $i,j$ for their projected turning speeds toward each other and $k_i,k_j$ for their kick rates. Under the same radial jump assumptions,

$$
\theta'=-(i+j),\qquad [\theta'']=2k_i i+2k_j j.
$$

Distinct rates determine both projections. Each unit ray's derivative is perpendicular to that ray, and its two dot products with the other independent rays are now known. This recovers all three direction derivatives. The initial lengths and pre-push length rates give all three relative velocities. Every additional point is located from its distances to the four anchors. Differentiating the squared distance differences recovers its relative velocity by the same invertible linear system. This is an exact local reconstruction up to a common rigid coordinate choice and translation velocity. No noisy conditioning guarantee is claimed.

One kick cannot always do this under unknown continuous forces. Put $X_i^\pm(t)=(I\pm tS)x_i+t_+ w_i$ with $S$ a nonzero skew rotation generator about the single kick direction, and only one $w_i$ nonzero along that axis. Every squared distance agrees because $Sx$ is perpendicular to both $x$ and the kick. Continuous inputs cancel gravity locally. For spanning $x_i$ the velocity fields differ in a common aligned frame. Thus two kicked bodies suffice and one can fail, even with exact range histories in this broader model.

### Reconstruction from squared distances

Run `python3 -B scripts/anchor_probe.py 100`. The [implementation](../scripts/anchor_probe.py) uses $4N-10$ links with squared distances and pre-kick rates, plus six jumps of squared-distance second derivatives on the anchor tetrahedron. It avoids differentiating an inverse cosine. The example uses the same gravity and medium equations as the main simulation, including unequal drag. The inference step needs no force parameters.

Let $P_i=X_i-X_0$ and $U_i=P_i'(0^-)$. For three independent anchor rays, set $G_{ij}=P_i\cdot P_j$ and $D_{ij}=U_i\cdot P_j$. Use $[P_i']=k_iP_i$ and assume $[P_i'']=c_iP_i$ for unknown $c_i$. The cosine rule gives $G,G'$ and $J=[G'']$ from the squared lengths, their initial rates and their curvature jumps. The product rule yields

$$
G'_{ij}=D_{ij}+D_{ji},\qquad
J_{ij}=(c_i+c_j+2k_i k_j)G_{ij}+2k_jD_{ij}+2k_iD_{ji}.
$$

Thus $c_i=(J_{ii}-2k_iG'_{ii})/(2G_{ii})-k_i^2$, $D_{ii}=G'_{ii}/2$, and for distinct $i,j$,

$$
D_{ij}=\frac{2k_iG'_{ij}-J_{ij}+(c_i+c_j+2k_i k_j)G_{ij}}{2(k_i-k_j)}.
$$

[Lean checks this elimination](../formal/Pulse.lean). The three $k_i$ must be distinct. Two nonzero kicks and one zero work. Solving with $G$ expresses each anchor velocity in the basis frozen at the measurement instant. For an extra body $m$, solve $Gx=(P_j\cdot P_m)_j$ for its position coefficients. Its velocity projections are $P_j\cdot U_m=G'_{jm}-\sum_i D_{ji}x_i$. A second solve gives its velocity coefficients. The reconstruction takes linear time in $N$ after forming the small factorization. Generating the test observations by direct gravity summation takes quadratic time. Nearly coplanar anchors or nearly equal kick rates amplify measurement errors.
