# Eleven available frames, exactly six required

[Try the frame picker](../index.html#camera) · [Lean proof](../formal/Camera.lean) · [Independent calculation](../scripts/camera_clock.py) · [Free timing](four-readings.md)

With free timing, [four readings](four-readings.md) can match the precision of a complete angle recording. A real camera may miss those instants. Here is a case where **even five adaptively chosen frames can fail, and six suffice**.

Use an instantaneous unit radial impulse, $k=1$, at frame zero. As in the [physical model](pulse-physics.md), let $\theta=\angle BAC$, $\omega$ the angular speed of ray $AB$ toward ray $AC$, and

$$
\theta''(t)=2\omega\,\mathbf 1_{t>0}+r(t),\qquad
|r(t)-r(u)|\le108|t-u|.
$$

The admissible angle is continuously differentiable, lies in $(0,\pi)$ and has the indicated one-sided second derivatives. The problem is to distinguish $\omega=+1$ from $\omega=-1$. Each reported angle may be wrong by at most $\epsilon=10^{-6}$ rad. Within $|t|\le0.05$ a camera with spacing $\Delta=1/110$ offers the eleven times $i\Delta$, $i=-5,\ldots,5$. Only those angle readings may be queried. All constants refer to this particular experiment.

## Six suffice

Take the frames $-3,-2,-1,1,2,3$ with weights $1,-9,15,-15,9,-1$ in that order. Write $y_j$ for the measured angle. Compute

$$
\widehat\omega=\frac{y_{-3}-9y_{-2}+15y_{-1}-15y_1+9y_2-y_3}{12\Delta^2}.
$$

The answer is the sign of $\widehat\omega$. In fact, for general residual slope cap $M$ the error obeys

$$
|\widehat\omega-\omega|
\le \frac{23}{24}M\Delta+\frac{25}{6}\frac{\epsilon}{\Delta^2}
=\frac{26171}{26400}<1
$$

where the equality uses $M=108$ and the stated clock and noise. This proves a sign guarantee even though the interval around the estimate can contain zero. Knowing the two possible speeds matters.

To see why, use the odd part $F(t)=(\theta(t)-\theta(-t))/2$. For positive time $F''=\omega+r_o$ with $r_o(0)=0$ and $|r_o'|\le M$ almost everywhere. Put $c=(-15,9,-1)/6$. On the noiseless data the estimator is $\sum_{j=1}^3 c_j F(j\Delta)/\Delta^2$. The linear part cancels and the quadratic part gives $\omega$. The residual contributes

$$
\Delta\int_0^3 K(x)r_o'(\Delta x)\,dx,\qquad
K(x)=\tfrac12\sum_{j=1}^3 c_j (j-x)_+^2.
$$

Here $K$ is $1-7x^2/12$ on $[0,1]$, $(3-2x)(9-4x)/12$ on $[1,2]$ and $-(3-x)^2/12$ on $[2,3]$. The signed integral is $5/6$. The area below zero from $3/2$ to $3$ is $1/16$. Hence $\int|K|=5/6+2/16=23/24$. The sum of absolute observation weights gives the other term. This stencil suffices to prove the sample count. We do not claim its radius is the smallest achievable with six frames.

## Why five cannot suffice

Follow any deterministic strategy on the report $90^\circ$ at each query. Even if it chooses the next time from the answers so far, it picks a definite set of at most five indices on this record. It suffices to exhibit a pair of admissible motions at opposite rates fitting those reports at those indices.

Put $x=t/\Delta$, $S=44\,000\,000$. Construct $\theta_\pm(t)=\pi/2\pm\Delta^2 f(x)/S$ with

$$
f(x)=P_2(x)+S x_+^2+
\sum_{m=0}^{19} w_m
\left[(2x+10-m)_+^3-(2x+9-m)_+^3\right].
$$

The quadratic $P_2$ fixes the first three values of $f$ at $-5,-4,-3$. The term $Sx_+^2$ gives the required curvature jump. On half-frame interval $m$ starting at $x=-5+m/2$, the cubic part has third derivative $48w_m$, and it is quadratic outside the twenty intervals. The five lists of integers in [Camera.lean](../formal/Camera.lean) satisfy

$$
|w_m|\le900\,000,\qquad \frac{48\cdot900\,000}{S\Delta}=108,\qquad
|f(i)|\le532\,400\ \Longrightarrow\ \frac{\Delta^2|f(i)|}{S}\le10^{-6}.
$$

The cubic terms are twice continuously differentiable, so the residual slope cap holds across every join. These are valid angles throughout the window. For detail, the cubic sum divided by $S$ is bounded by $|x+5|^3/6$ by three integrations from $-5$. The first three normalized samples have magnitude at most 1. Writing $P_2/S=a+b(x+5)+c(x+5)^2$ gives $|a|\le1$, $|b+c|\le 2+1/6$ and $|2b+4c|\le2+8/6$, hence $|c|\le4$, $|b|\le7$. On $|x|\le5.5$ these estimates give $|f|/S<750$ and an angular deviation below $0.062$ rad. The [same construction of B and C](pulse-physics.md#can-a-real-trajectory-attain-the-lower-bound) realizes both angles with continuous ordinary forces. They need not be the default wind field.

### Five short integer certificates

Each row below can report $90^\circ$ at every index **outside** the displayed set. A reflected example replaces $f(x)$ by $-f(-x)$, preserving the positive curvature jump. Negating the angle deviation then supplies the negative spin.

| Example | Indices outside the error band | Reflected indices |
|---|---|---|
| A | $2$ | $-2$ |
| B | $0,1$ | $-1,0$ |
| C | $-1,1$ | $-1,1$ |
| D | $-3,3,4$ | $-4,-3,3$ |
| E | $-5,-4,3,4,5$ | $-5,-4,-3,4,5$ |

To defeat every example, a selection must hit all sets in both columns. A requires both $\pm2$. B and C require two of $-1,0,1$. D and E require at least two further indices because no single index hits all four outer sets. The total is at least six. This includes repeated or adaptive queries. No probability assumption enters the count.

### How to check the certificates

The [Lean proof](../formal/Camera.lean) computes the eleven samples from the first three via the third forward difference. For $j=0,\ldots,7$ and $x=j-5$,

$$
f(x+3)-3f(x+2)+3f(x+1)-f(x)
=S\mathbf 1_{j\in\{3,4\}}+
(1,7,16,16,7,1)\cdot(w_{2j},\ldots,w_{2j+5}).
$$

This follows by expanding the truncated powers in $f$. The quadratic drops out. `fiveBlind` verifies the integer limits and the coverage of all selections with at most five queries. `sixSigns` verifies the upper arithmetic given the integral bound above. The analytic interpretation and physical realization are separate. A linear program supplied candidate numbers. The proof only uses their explicit integer values.

Run an independent check with the [Python script](../scripts/camera_clock.py). It reads the same five integer lists but evaluates the truncated powers directly. It checks all $\binom{11}{5}=462$ selections, reports one pair of histories for your choice, and reintegrates the physical trajectories.

```sh
python3 -B scripts/camera_clock.py --frames -4 -3 -2 1 2
just proof
```

**An experiment without a speed prior.** At a slightly faster clock of 114 frames per time unit, compare the best symmetric four-reading bound with the same six weights. In the wind example the positive trial gives approximately $0.97028\pm0.98636$ with four and $0.97507\pm0.96205$ with six. Only the latter interval excludes zero. This numerical comparison is separate from the exact sample-count theorem at 110.
