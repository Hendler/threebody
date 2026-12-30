# How accurate can a distance forecast be?

[Run the forecast](../scripts/forecast.py) · [Example input](../examples/windy.json) · [Earlier paper](archive/hiding-spin.pdf) · [Can forces hide a spin?](masking.md)

Assume we know the full initial positions and velocities. We want **one number**, the distance between bodies 0 and 1 at time $T$. No future observations arrive before the prediction. We know the force law and a bound $A$ on any extra acceleration of each body. The unknowns can differ across bodies and vary with time.

```sh
python3 -B scripts/forecast.py
python3 -B scripts/forecast.py --horizon 0.05
python3 -B scripts/forecast.py --ic examples/windy.json --unknown-accel 0.05 --tolerance 0.001
```

| Horizon | Extra acceleration allowed | Nominal range | Best worst-case absolute error, approximately | Can the exact model meet 0.001? |
|---:|---:|---:|---:|---|
| 0.10 | 0.20 | 3.979815 | 0.001939 to 0.002003 | No |
| 0.05 | 0.20 | 3.989953 | 0.000492 to 0.000500 | Yes |
| 0.10 | 0.05 | 3.979815 | 0.000485 to 0.000501 | Yes |

An individual run could have zero error. The lower bound says **every predictor fails on some allowed input** if the requested tolerance is smaller. The upper bound gives a sufficient tolerance for the exact nominal solution. In between, these estimates leave the question undecided. The bracket is on the optimal worst-case error, not a confidence interval.

## What the model includes

Use consistent dimensionless units, $G=1$, and the coordinate frame in the file. The example values are illustrative. Each massive uncharged point obeys

$$
\ddot x_i=F_i(x)-\gamma_i\dot x_i+u_i(t),
\qquad
F_i(x)=\sum_{j\ne i}m_j\frac{x_j-x_i}{\|x_j-x_i\|^3}
+\gamma_i(w_0+s z_i e_x)+\beta_i(\theta_0+g\cdot x_i)e_z+b_i .
$$

| JSON field | Interpretation |
|---|---|
| `bodies[i].mass`, `pos`, `vel` | Positive mass and two three-component vectors |
| `environment.wind`, `shear` | Background air velocity $w_0$ plus horizontal wind increasing by $s$ per unit height |
| `bodies[i].drag` | Nonnegative relaxation rate $\gamma_i$. Acceleration from drag is proportional to wind velocity minus body velocity |
| `environment.offset`, `gradient` | Temperature anomaly $\theta_0$ at the origin and a three-component spatial gradient $g$ |
| `bodies[i].lift` | Signed vertical acceleration $\beta_i$ per unit anomaly |
| `bodies[i].bias` | Other known, constant acceleration $b_i$. Divide a known force by the body's mass |

All environmental terms default to zero. The parser rejects unknown fields. Optional `charge` must be zero. It accepts `barycentric` as metadata and always uses the supplied coordinates without recentering. Omit them and set `--unknown-accel 0` for pure gravity. The library [`simulate`](../scripts/forced_motion.py) accepts a `disturbance(t)` callback returning one additional acceleration vector per body. The callback lets you simulate a specific history. The forecast CLI instead uses $u=0$ for its nominal run and considers **all** measurable inputs with $\|u_i(t)\|_2\le A$ for its bounds. An example of a time-dependent input is in the [tests](../scripts/test_pair_forced.py).

The [linear drag](https://galileo.phys.virginia.edu/classes/311/notes/fluids2/node7.html) and lift terms are simple response models. Temperature itself does not accelerate a point mass. The lift coefficient needs calibration to a physical coupling such as buoyancy. This model prescribes a temperature field and a wind profile. It omits fluid flow evolution, heat transfer, body shape, rotation of extended bodies, and turbulent fluctuations except as bounded residuals. Moving or rotating the system relative to these fields can change the answer. The [gravity-only reconstruction](pair-motion.md) cannot in general supply the full initial state in this frame.

## A check before integrating

Write $\|x\|_\infty=\max_i\|x_i\|_2$. Take the minimum initial separation $D$, radius $\rho=D/4$ and $\delta=D-2\rho$. As long as each body stays in its starting ball, every separation is at least $\delta$. Let $M=\max_i\sum_{j\ne i}m_j$, $V=\max_i\|\dot x_i(0)\|_2$ and $\Gamma=\max_i\gamma_i$. The code uses

$$
L=\frac{4M}{\delta^3}+\max_i(\gamma_i|s|+|\beta_i|\|g\|_2),\qquad
B=\|F(x(0))\|_\infty+L\rho .
$$

Here $L$ bounds position sensitivity. The derivative of $r/\|r\|^3$ has operator norm $2/\|r\|^3$, and subtracting two positions costs at most twice their maximum change. The product of starting balls is convex, so the bound holds along each segment of configurations. Thus $F$ is $L$-Lipschitz there and its norm is at most $B$.

Require

$$
VT+(B+A)T^2/2 < \rho,\qquad AT^2<\delta,\qquad LT^2/2<1.
$$

With nonnegative drag the velocity response to acceleration has kernel $e^{-\gamma_i(t-\tau)}\le1$. Integrating twice bounds each displacement by $Vt+(B+A)t^2/2$ until a first exit. The strict inequality rules out that exit, so the estimate holds through $T$. For the nominal path replace $A$ by zero. Failure of a check means the bound is inconclusive. Try a shorter horizon.

## A two-sided limit on accuracy

Let $d_u(T)$ be the actual distance and $d_0(T)$ its value under zero disturbance. The smallest possible worst-case absolute error over point forecasts $p$ is bounded by

$$
\frac{AT^2}{1+\Gamma T+LT^2/2}
\ \le\ \inf_p\sup_u |p-d_u(T)|
\ \le\ \frac{AT^2}{1-LT^2/2}.
$$

**Lower bound.** Write $c=A/(1+\Gamma T+LT^2/2)$ and $R(t)=ct^2/2$. Let $e$ point from body 0 to 1 in the nominal final configuration. Set $\sigma_0=-1,\sigma_1=1$ and all other $\sigma_i=0$. Construct two paths from the same exact initial state,

$$
x_i^\pm(t)=x_i^0(t)\pm\sigma_i R(t)e .
$$

They stay inside the balls by the nominal displacement estimate plus $R(t)\le At^2/2$. Substitution gives the required inputs

$$
u_i^\pm=\pm\sigma_i(c+\gamma_i ct)e-\big(F_i(x^\pm)-F_i(x^0)\big).
$$

Even unshifted bodies can need compensation for the changed gravity. Every input has norm at most $c+\Gamma ct+LR(t)\le A$. The distances at the horizon are $d_0(T)\pm2R(T)$ because $2R(T)\le AT^2<\delta$. Any single prediction misses one by at least $2R(T)$. The argument allows the future inputs to start immediately, regardless of past readings.

**Upper bound.** Use $p=d_0(T)$. Let $E$ be the maximum position deviation of any body from its nominal path throughout the interval. The velocity differences start at zero. The same damping kernel gives $E\le(A+LE)T^2/2$. Since the distance changes by at most $2E$, rearrangement gives the upper bound. For fixed $A>0$ the leading worst-case error is therefore exactly $AT^2$ as $T\downarrow0$.

## Scope

The lower bound requires independently variable accelerations on all bodies. Under pure gravity an identical unknown acceleration on every body cancels from all relative distances. If the only uncertainty is one common gust or a specific stochastic process, the reachable paths can be much more restricted. Independent bounds that enclose those paths still give the upper estimate. Brownian motion has different assumptions.

[Lean](../formal/Forecast.lean) checks the scalar budget and the two-distance argument and solves the upper inequality. The ODE estimates above are mathematical arguments outside Lean. The reported decimals use ordinary floating point and fixed-step RK4. They exclude integration, rounding, initial-state and calibration errors. The command limits input to 64 KiB, 2 through 32 bodies, 2,000 steps and $\text{steps}\times N^2\le200{,}000$.
