# Four angles recover a hidden spin

[One-page paper](archive/four-readings.pdf) · [Physics and simulator bounds](pulse-physics.md) · [Lean checks](../formal/README.md) · [Sampling code](../scripts/angle_recovery.py)

A camera sees the angle $\theta=\angle BAC$. How well can it measure the rotation of **one** ray, $AB$, when $AC$ can turn too? A radial push gives $AB$ a distinctive change in angular acceleration. The following result gives the best possible worst-case precision under explicit error limits. It also says **when to take the pictures**.

## The short rule

Take the time of the push to be its centroid. Denote the signed angular speed of the unit ray $e=(B-A)/|B-A|$ toward the unit ray $f=(C-A)/|C-A|$ at that time by

$$
\omega=e'(0)\cdot \frac{f(0)-e(0)\cos\theta(0)}{\sin\theta(0)}.
$$

This is a projected speed in 3D. In the plane with $AC$ counterclockwise from $AB$ through less than $\pi$, it is the counterclockwise angular speed of $AB$. Measuring $\theta'$ alone mixes the two rays.

* Push B along the instantaneous vector $B-A$ with acceleration $k\,p(t)(B-A)$, $k>0$. The nonnegative profile $p$ has unit integral, mean zero and variance $\sigma^2$. Write $H(t)$ for its cumulative integral. A velocity impulse $\Delta v_B=k(B-A)$ uses the unit step $H$ and $\sigma=0$.
* Observe $y(t)=\theta(t)+n(t)$ with $|n(t)|\le\epsilon$ in radians, $0<\epsilon<\pi/2$. No independence, distribution or smoothness of the errors is assumed.
* Assume $\theta$ is continuously differentiable, $0<\theta<\pi$, and
  $$\theta''(t)=2k\omega H(t)+r(t),\qquad |r(t)-r(z)|\le M|t-z|,$$
  with $M>0$. At an impulse use the one-sided second derivatives. The same residual must extend across zero. For a finite push the bound is on what remains **after** the cumulative response is removed. It needs physical justification. See the [derivation and checks for the demo](pulse-physics.md).

Define

$$
h=(3\epsilon/M)^{1/3},\qquad c=\sqrt{3(h^2+\sigma^2)},\qquad a=c-h,\quad b=c+h.
$$

**Short-push theorem.** Suppose the push fits in $[-a,a]$ and $3\sigma^2\le h^2$. Read the angle at $-b,-a,a,b$. With $D(t)=[y(t)-y(-t)]/(2t)$, use

$$
\widehat\omega=\frac{2[D(b)-D(a)]}{k(b-a)(1-\sigma^2/(ab))},
\qquad |\widehat\omega-\omega|\le E=\frac{Mc}{k}.
$$

The estimator needs no other details of the waveform. **For every fixed even profile** in this short class, no deterministic rule with the entire noisy angle history can guarantee smaller absolute error. This holds even if the rule knows the profile. Thus the same bound is optimal when the profile is unknown and the admissible shapes include an even one with the given moments. The upper bound also works for skew profiles. We do not claim a matching lower bound for each known skew profile.

An even profile means $p(-t)=p(t)$. The push may be flat, tapered or have several peaks. The assumptions on the residual must hold on the observation window. In the lower bound the examples can be continued for as long as desired.

For an impulse, $b/a=2+\sqrt3$. Reducing the noise cap eightfold halves $E$. For a flat push of half-width $\delta$, $\sigma^2=\delta^2/3$. For a triangle of half-width $\sqrt2\,\delta$, the variance is identical. The error law separates the measurement and pulse contributions in **squared** error even though no probability model is involved.

## Upper bound for any shape

Think of $T$ as a time distributed with density $p$. This is a way to integrate the applied push. Put $R(t)=H(t)-H(-t)=\Pr(|T|\le t)$ for $t>0$. Use $R(t)=1$ for an impulse. Set

$$
Z(t)=\int_0^t(t-z)R(z)\,dz=\tfrac12\mathbb E (t-|T|)_+^2,
\qquad L(t)=2Z(t)/t.
$$

For $t>0$ the odd part $F(t)=[\theta(t)-\theta(-t)]/2$ satisfies
$F''=k\omega R+r_o$, where $r_o(t)=[r(t)-r(-t)]/2$ is $M$-Lipschitz and vanishes at zero. Integrating twice gives

$$
D(t)=\theta'(0)+k\omega L(t)/2 + U(t)+\nu(t),\quad
U(t)=\frac1t\int_0^t(t-z)r_o(z)\,dz,\quad |\nu(t)|\le\epsilon/t.
$$

Since $U'(t)=t^{-2}\int_0^t z r_o(z)\,dz$, we have $|U'(t)|\le Mt/3$. For any $0<a<b$ with $L(b)>L(a)$ this proves

$$
\widehat\omega_{a,b}=\frac{2[D(b)-D(a)]}{k[L(b)-L(a)]},\qquad
|\widehat\omega_{a,b}-\omega|\le
B(a,b)=\frac{M(b^2-a^2)/3+2\epsilon(1/a+1/b)}{k[L(b)-L(a)]}.
$$

Outside the push $L(t)=t-2\mathbb E|T|+\sigma^2/t$. Subtracting cancels the first absolute moment. Inserting $a=c-h$, $b=c+h$ and $Mh^3=3\epsilon$ gives $B=Mc/k$. In particular the four angle readings need no velocity, range derivative, fitted orbit or estimate of the common angular drift.

## A matching pair of histories

Use dimensionless time $x=t/h$. Below, $R,Z,L$ refer to the rescaled push, $Y=|T|/h$, and $m=\mathbb E Y^2=\sigma^2/h^2$. For the short rule put

$$
s=c/h=\sqrt{3+3m},\quad u=s-1,\quad v=s+1.
$$

Consider the two possible angle traces $\theta_\pm(t)=\pi/2\pm\epsilon g(t/h)$ at rates $\omega_\pm=\pm Mhs/k$. Extend $g$ oddly from $x\ge0$. Through $v$ take

$$
g(x)=\frac{(s-x)^3-3(s-x)}2-\frac{3s}2\,\mathbb E(Y-x)_+^2.
$$

At zero the terms cancel. Since $(x-Y)_+^2+(Y-x)_+^2=(x-Y)^2$, this is also $3sZ(x)-x^3/2+\lambda x$ for a constant $\lambda$. Thus $g''=3sR-3x$. For an even push, $R(x)=2H(hx)-1$ on the positive side. In physical time the residual for $\theta_+$ is $-k\omega_+-Mt$ on the whole central window, with the opposite residual for $\theta_-$. This uses $Mh^3=3\epsilon$.

**Why it stays in the sensor band.** The cubic $P(x)=((s-x)^3-3(s-x))/2$ stays in $[-1,1]$ on $[0,v]$ since $\sqrt3\le s\le2$. It touches $-1$ at $u$ and $+1$ at $v$. The subtracted term vanishes from $u$ onward. Before $u$ the support bound $Y\le u$ gives $(Y-x)_+\le Y(u-x)/u$. Consequently

$$
0\le P(x)-g(x)\le \frac{s(s^2-3)}{2u^2}(u-x)^2\le (u-x)^2.
$$

The last inequality follows from $(s-2)(s^2+1)\le0$. Yet $P(x)+1=(u-x)^2(s+2-x)/2\ge 3(u-x)^2/2$ there. The only contacts on the positive half are exactly $u,v$.

Both histories can therefore report a constant $\pi/2$ at every time. Any answer to that record misses one of the opposite rates by at least $E$. The [physical construction](pulse-physics.md) shows how to realize the two traces with continuous background forces. The argument concerns the whole admissible class, even though the default simulated orbits are much easier to distinguish.

The extension past $v$ for a short pulse is particularly simple. Use $g(v+z)=1-z^2(3-z)/2$ up to $z=2$, then reflect back and repeat. The first two derivatives match. The third derivative has magnitude 3 almost everywhere. The cumulative push has already finished, so the residual stays $M$-Lipschitz. No extra accuracy is guaranteed by recording for longer.

## The one-bit question has an exact threshold

Suppose an independent measurement tells us the magnitude $\Omega>0$. Only $+\Omega$ and $-\Omega$ are possible. For a fixed even short push a guaranteed sign test exists **if and only if $\Omega>E$**.

* Above the threshold, take the sign of the four-reading estimate. An error at most $E$ cannot flip it.
* At or below it, multiply $g$ by $\Omega/E$. This scales both the rate and the required residual slope while keeping the histories within the noise band. Opposite rates can still produce exactly the same continuous record.

For an ideal impulse this is a sensor specification,

$$
\epsilon < \frac{k^3\Omega^3}{9\sqrt3\, M^2}.
$$

With $k=\Omega=1$ and $M=108$, the cutoff is approximately $5.499831$ microradians. Five suffices and 5.5 does not. This is about distinguishing **known alternatives**. With no speed prior, the demo instead reports a direction when the estimated interval excludes zero. A zero-containing interval alone does not prove impossibility for that particular trial.

## Are all four readings necessary?

Yes on the **shortest sufficient symmetric window** $[-hv,hv]$, for finite deterministic sampling strategies and a fixed even profile. The argument also applies to the longer-pulse construction below.

Follow the strategy on flat reports. If it omits one of $\pm u,\pm v$ in normalized time, at most three queried times touch the edges of the band. Write $W$ for the odd extension of $Z$. Interpolate $W$ at those contacts by a polynomial $P_2$ of degree at most two. Replace $g$ by

$$
g+\eta(W-P_2),\qquad \eta>0.
$$

This increases the normalized rate $s$ by $\eta/3$. Subtracting the new cumulative response changes the residual only by a constant. Contact values are unchanged. Every other queried time has strictly positive slack, so a small enough $\eta$ works for all the finitely many readings. The perturbed angles remain inside $(0,\pi)$ on the window. Both signs still give exactly the same reports at every query, including adaptive queries. The strategy cannot attain the original guarantee. Thus on this window a four-query strategy attaining it must use these four times on the flat record.

Even a continuous but strictly shorter symmetric recording fails. Add $\eta W$ alone. On $[0,v']$ with $v'<v$ there is uniform slack below the upper wall and $W\ge0$. Odd reflection handles negative times. This establishes the stated minimum window. We make no uniqueness claim for arbitrary designs on a larger window.

## Long pushes and actuator design

Take any known even nonnegative profile that is nonincreasing for positive times and has finite total area one. Assume bounded piecewise continuous density. Its rescaled $R$ is nondecreasing and concave. The impulse is a separate limiting case. **Minimizing $B(a,b)$ over positive offsets is globally minimax**, including among rules that use the entire continuous history. The inner reading, or even both readings on one side, may lie within the push.

Here is the argument in normalized variables. The dimensionless objective is

$$
S(u,v)=\frac{v^2-u^2+2(1/u+1/v)}{3[L(v)-L(u)]},\qquad 0<u<v.
$$

Since $0<L'(x)=2x^{-2}\int_0^x zR(z)\,dz\le1$, it tends to infinity as $v$ grows, $u$ tends to zero with $v$ bounded, or the two offsets coalesce. A minimizer is interior. Put $s=S(u,v)$. Choose $\lambda$ so that $g(x)=3sZ(x)-x^3/2+\lambda x$ has $g(u)=-1$. The equation for $S$ gives $g(v)=1$. Differentiating the contact equations at a stationary pair, where both derivatives of $S$ vanish, gives $g'(u)=g'(v)=0$.

The curvature $g''=3(sR-x)$ is concave and initially zero. It must take positive and negative values between $u$ and $v$ because $g'$ starts and ends at zero while its integral there is positive. Thus $g'$ first increases and then decreases. In particular $g$ drops from zero to $-1$ and then rises to $+1$, with no additional contacts. The earlier two-history proof applies on this window. Any pair satisfying these stationary contacts gives the same guarantee. Two optimal pairs must agree. On the smaller window the longer construction differs by a linear term, which can keep both contacts in the band only if that term is zero.

**Why the tail still fits when thrust continues.** Let $\ell=v-sR(v)>0$ and $\kappa=1-sR'_+(v)>0$. Concavity gives $g''(x)\le3[-\ell+\kappa(v-x)]$ for $0<x<v$. Integrating backwards from $g'(v)=0$ gives $g'(v-z)\ge3\ell z-3\kappa z^2/2$. Thus $v-u\ge2\ell/\kappa$ and

$$
2=g(v)-g(u)\ge \int_0^{2\ell/\kappa}(3\ell z-3\kappa z^2/2)\,dz
=2\ell^3/\kappa^2.
$$

Continue with $g(v+z)=1-z^2(3\ell-\kappa z)/2$ up to $2\ell/\kappa$, then reflect and repeat. The bound just proved keeps the curve inside the band. Its third derivative is $\pm3\kappa$ almost everywhere. Since $0\le sR'\le1-\kappa$ on this tail, $|g'''-3sR'|\le3$. This is exactly the required residual bound. The continuation matches value, slope and curvature at all joins.

**A design consequence.** Fix $k,M,\epsilon$ and a peak fractional acceleration $A$ with $kp(t)\le A$. Among these symmetric unimodal pushes, the shortest full-strength rectangle, of half-width $k/(2A)$, minimizes the worst-case uncertainty. In physical units its $R(t)=\min(2At/k,1)$ dominates every competitor. The formula for $L'$ then gives at least as much gain at every sample pair. Taking the minimum of the sharp bounds proves the claim. This comparison fixes the residual budget. Changing the actuator may also change $M$ in a real system. The cap is on acceleration **per unit separation**, not on mechanical power.

## Calculating the long-pulse times

For a rectangle write $d=\delta/h$, where $2\delta$ is its duration. In normalized time $L(x)=x^2/(3d)$ for $0<x<d$ and $L(x)=x-d+d^2/(3x)$ otherwise. When $d\le1$ the short formula applies. If $d>1$, define

$$
p=d/u,\quad e=p^3/d^2,\quad s=d+e,\quad
w=e+\sqrt{e^2+p(p^2-1)/d},\qquad v=d+w.
$$

Find $1<p<2$ by solving $p(p^2-3)/2+w^2(w-3e/2)=1$. Indeed the central curve is $g(x)=((x/u)^3-3x/u)/2$ for $x\le d$. At $x=d+y$ it is
$g(d)+3p(p^2-1)y/(2d)+3ey^2/2-y^3/2$. Its outer maximum occurs at $y=w$. For each $y>0$ this polynomial increases strictly with $p$, so its peak increases strictly. The peak is $-1+2/d^6<1$ at $p=1$ and exceeds 1 at $p=2$. This proves existence and uniqueness and gives a small bisection problem.

For a triangular push $R(x)=1-(1-x/d)_+^2$. The implementation tries $s>d/2$ and finds the positive zero $q$ of $sR(x)-x$. After imposing $g'(x)=0$, the contact height is $x^3-3s\int_0^x tR(t)\,dt$. It decreases to $q$ and then increases. If the minimum exceeds $-1$, increase $s$. Otherwise find the inner $-1$ and outer $+1$ contacts by bisection. The two required initial slopes agree at the solution. The gap between the lower and upper constraints on $\lambda$ increases strictly with $s$, with derivative $3[Z(v)/v-Z(u)/u]>0$ by stationarity. The rectangle of width $2d$ has smaller $R$, so it supplies a conservative upper bracket (also $s\le d+3$ by trying $u=d+1$, $v=d+3$ for that rectangle). The code checks the resulting radius against $B$.

## Perfect angle or range histories

For a flat pulse of half-width $\delta>0$ with $\epsilon=0$, the estimator $[\theta''(\delta)-\theta''(-\delta)]/(2k)$ has error at most $M\delta/k$. The angles determine these curvatures exactly in this ideal continuous-record experiment. Constant angles with rates $\pm M\delta/k$ attain that ambiguity. The [second animation](../index.html#perfect) even keeps **all three lengths identical** with one shared control law. For an impulse, exact one-sided curvatures recover the spin without this floor.

More generally, for bounded density $p$ the perfect-record radius is $M/(2k\|p\|_\infty)$ using the essential supremum. A constant angle allows either sign at that speed. Conversely apply the residual bound to every interval with a nonzero push increment. Each difference of curvatures divided by $2k$ times the push increment gives an interval for $\omega$ of radius $M$ divided by twice $k$ times the average density. The intersection has radius at most the infimum of these radii. For piecewise continuous profiles the supremum of interval averages equals the essential supremum.

## What is established here?

The mathematical statement concerns a single push and an angular observation with deterministic bounded errors. It is a worst-case guarantee. It does not assert that extra frames have no statistical value, or that the default vacuum orbit is itself a worst case. The fixed-clock option searches symmetric pairs on the clock and makes no optimality claim about all grid algorithms. In a [separate fixed-clock experiment](camera.md), five readings can fail and six guarantee the sign.

[Lean](../formal/README.md) checks the normalized minimax certificate, the moment envelope argument, the box-pulse formulas given their scalar hypotheses, the perfect flat-pulse bound and the projected jump algebra. The calculus, actuator comparison, existence arguments, sample necessity, tail continuation and physical realizations are mathematical arguments here and in the [mechanics note](pulse-physics.md).

**Related work.** Woffinden and Geller study [angles-only observability using maneuvers](https://doi.org/10.1109/TAES.2009.5259193). [Optimizing rendezvous maneuvers](https://www.jseepub.com/EN/10.23919/JSEE.2023.000091) likewise predates this experiment. Seeber and Haimovich study [optimal differentiation with bounded noise](https://arxiv.org/abs/2111.12638) and Haimovich and coauthors study [sampled differentiation](https://arxiv.org/abs/2106.05320). The use of extremal splines in differentiation inequalities has [a long history](https://arxiv.org/abs/1412.0609). The proposed contribution is the four-contact result for the coefficient of a cumulative push in angular acceleration, including the timing variance rule and the matching physical examples. Priority has not been established.
