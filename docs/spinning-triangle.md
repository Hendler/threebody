# Which spinning formations can we follow with one frequency?

[3D experiment](https://hendler.github.io/threebody/) · [One page](../academic_paper.pdf) · [Python](../scripts/spin_step.py) · [Browser](../web/spin-step.js) · [Lean algebra](../formal/OrbitStep.lean) · [Tests](../scripts/test_pair_spin_step.py)

**A small push straight up has a special advantage.** Start with a spinning equilateral triangle. Lift one corner a little. Its height changes immediately, but its distances to the other corners change only at second order. To first order every possible vertical motion oscillates at the original spin rate. Fit that one rate and the calculation follows all these motions exactly to first order.

**The converse matters.** For the algorithm below this works for *every* vertical perturbation of a rotating planar Newtonian formation exactly when all pair distances are equal. Three bodies can do it. Four distinct points in a plane cannot. A single special tilt may still work. This is a test for one specific integration rule, not a barrier to other ways of solving the problem.

## The rule

Use two directed arrows $C-B,A-C$ and their velocities. Their negative sum supplies the third side. With the masses, center of mass and its constant velocity, this retains the entire 3D state. The paper reverses the first arrow for the drawing. For more bodies, take any independent set of relative vectors, or work in the center-of-mass frame.

Write $x$ for all relative coordinates and $A(x)$ for their relative acceleration. For each body $i$, compute $G\sum_{j\ne i}m_j(q_j-q_i)/\lVert q_j-q_i\rVert^3$ and take the corresponding differences. [The code](../scripts/triangle.py) groups terms pair by pair. No attraction is dropped. The force here depends only on position.

Choose a fixed step $h$ and a nominal angular frequency $w$. Use $w^2=GM/L^3$ for a rotating triangle of side $L$ and total mass $M$. For a hierarchy use the inner Kepler rate from the two inner masses and semimajor axis. The choice uses starting data only. Precompute

$$
\theta=wh,\quad c=\cos\theta,\quad
b=h^2\left(\frac{1}{4\sin^2(\theta/2)}-\frac1{\theta^2}\right),\quad
d=\frac{\theta/\sin\theta-1}{2\theta^2}.
$$

Take $0\le\theta<\pi$ with $b=h^2/12,d=1/12$ at zero. This restriction alone does not ensure that close passages are resolved. Store a shifted position $z_n=x_n-b a_n$ where $a_n$ is the sampled acceleration. After startup repeat

$$
\begin{aligned}
z_{n+1}&=2z_n-z_{n-1}+h^2a_n,\\
p&=a_{n-2}+(1+2c)(a_n-a_{n-1}),\\
a_{n+1}&=A(z_{n+1}+bp),\\
x_{n+1}&=z_{n+1}+b a_{n+1}.
\end{aligned}
$$

Thus there is one new evaluation of gravity and no force derivatives, trigonometry or iteration in the loop. The shift makes a fitted Numerov formula explicit with a three-sample prediction. Unlike the [local curve fit](fitted-orbit.md), this version needs a frequency estimate and stores past samples.

**Start and read out.** Set $a_0=A(x_0)$ and $Q(t)=x_0+v_0\sin(wt)/w+a_0(1-\cos(wt))/w^2$, using limits for $w=0$. Take

$$
x_1=Q(h)+\frac{h^2}{3}\left[A(Q(h/2))-a_0\cos(\theta/2)+wv_0\sin(\theta/2)\right].
$$

Set $a_1=A(x_1)$, initialize both shifts and seed $a_{-1}=2ca_0-a_1$. For $n\ge1$ the velocity output is

$$
v_n=\frac{x_{n+1}-x_{n-1}}{2h}-hd(a_{n+1}-a_{n-1}).
$$

This uses one extra step for the last velocity. There are $N+3$ gravity samples altogether, or $N+2$ for positions alone.

## Exactness and its converse

**Theorem.** Consider a collision-free rigid planar rotation under Newtonian gravity, with positive masses and angular speed $w>0$. Use the rule above with this frequency in exact arithmetic. It reproduces the unperturbed solution. Its position and velocity errors have zero first derivative for **every** perpendicular perturbation of positions and velocities, at every step for all small $h$, if and only if all distances are equal.

**Proof.** Center the motion. Each unperturbed coordinate satisfies $x''=-w^2x$. The launch is exact because $Q$ equals the orbit and the correction vanishes. A harmonic sequence satisfies $a_{n+1}+a_{n-1}=2ca_n$, so the seed and predictor are exact. The identity $2(1-c)(1+bw^2)=h^2w^2$ makes the shifted step exact. Substituting sine and cosine in the centered velocity gives the true velocity. This also applies to any rigid collinear rotation in its plane.

Let $y_i$ be an infinitesimal displacement normal to the plane, relative to the center. The derivative of every distance in this direction vanishes. The in-plane first variation is zero. The normal variation satisfies $y''=-Dy$ where

$$
(Dy)_i=G\sum_{j\ne i}\frac{m_j(y_i-y_j)}{r_{ij}^3}.
$$

The distances $r_{ij}$ remain constant. This operator is self-adjoint in the mass inner product, with quadratic form $G\sum_{i<j}m_i m_j(y_i-y_j)^2/r_{ij}^3$. It is positive definite on centered vectors. Each numerical force sample linearizes at the true rotating solution, including the launch midpoint. Thus each normal mode with eigenvalue $\lambda$ follows the very same numerical rule applied to $y''=-\lambda y$.

If the distances all equal $L$, then $D=w^2 I$ on centered vectors. The harmonic argument applies to every normal variation. Conversely launch one centered eigenmode at $y(0)=0,y'(0)=1$. The first numerical value minus the exact one is

$$
\begin{aligned}
&\frac{\sin\theta}{w}+\frac{h^2(w^2-\lambda)}3\frac{\sin(\theta/2)}{w}
 -\frac{\sin(\sqrt{\lambda}h)}{\sqrt{\lambda}}\\
&\qquad=\frac{(w^2-\lambda)(w^2+6\lambda)}{720}h^5+O(h^7).
\end{aligned}
$$

The leading coefficient must vanish. Positivity gives $\lambda=w^2$ for every centered mode. Since translations have eigenvalue zero, $D$ is $w^2$ times the projection that subtracts the mass mean. Comparing off-diagonal entries gives $Gm_j/r_{ij}^3=w^2m_j/M$ for every distinct pair. All distances coincide. At most three distinct points are equidistant in a plane, proving the assertion. For example, a rotating square has a vertical mode in which alternate corners move up and down. Its squared frequency is $4Gm/L^3$ while the squared spin is $(2+1/\sqrt 2)Gm/L^3$.

## Fixed-time accuracy

**Bound.** Perturb the initial positions and velocities of an equilateral rotation by $\delta$ times any fixed vectors normal to its plane. In the coefficients use $w(1+\rho)$, allowing a small relative error in the nominal rate. On each fixed interval $[0,T]$ in fixed units, for small $h,\delta,\rho$,

$$
\max_{nh\le T}\big(\lVert x_n-x(nh)\rVert+\lVert v_n-v(nh)\rVert\big)
\le C_T(\delta^2+|\rho|)h^4 .
$$

This is an upper bound. The constant can grow with the time horizon. The measured ratios below are examples. The claim excludes floating-point errors. In-plane changes can already affect lengths at first order.

**Proof.** Put $s=\delta^2+|\rho|$. The reference orbit and its small perturbations stay in a smooth compact region away from collisions up to $T$ plus a short extension for the final velocity. Insert exact samples into each equation, with $a^*_n=A(x(nh))$ and $z^*_n=x(nh)-b a^*_n$.

* The launch position defect is $O(sh^5)$. Expand $Q(h)$ and the midpoint correction. The latter supplies $(a'_0+w_f^2v_0)h^3/6+(a''_0+w_f^2a_0)h^4/24$ where $w_f=w(1+\rho)$. These cancel the third and fourth order defects in $Q$.
* The shifted second-difference defect is $O(sh^6)$ because $b=h^2/12+O(h^4)$ cancels the fourth-order term. The predictor defect is $O(sh^3)$ since it is the difference of successive residuals $a^*_{j+1}-2ca^*_j+a^*_{j-1}$. The artificial seed has defect $O(sh^2)$.
* The centered velocity defect is $O(sh^4)$ by $d=1/12+O(h^2)$ and Taylor expansion.

In each case the usual power of $h$ factors out with smooth remainder by Taylor's integral formula. At $\delta=\rho=0$ the remainder and its first $\delta$ derivative vanish by the harmonic argument above, including for the midpoint sample. Applying Taylor's formula in $\delta$ and a first derivative bound in $\rho$ supplies the factor $s$.

To see that sample reuse preserves the orders, let $e_n=z_n-z_n^*$ and $f_n=a_n-a_n^*$. Up to index $n$, denote the maxima of their norms by $E_n,F_n$, excluding the artificial seed. The launch gives $e_0=0$ and $e_1,f_1=O(sh^5)$. The Lipschitz force law, bounded predictor coefficients and $b=O(h^2)$ imply

$$
F_n\le C E_n+Ch^2F_n+Csh^4.
$$

The final term includes the seed at the first use. Absorb $Ch^2 F_n$. The error of the shifted difference quotient $u_n=(e_n-e_{n-1})/h$ satisfies $u_{n+1}=u_n+h f_n+O(sh^5)$, and $e_{n+1}=e_n+h u_{n+1}$. Starting at $u_1=O(sh^4)$, the running maximum of the two errors grows by at most a factor $1+Ch$ plus $Csh^5$ per step. Iteration bounds it by $C_T sh^4$ and keeps samples in the regular region. Recovering $x$ adds $b f_n$. Its centered velocity contribution is $O(hF_{n+1})$, so both outputs have the claimed order.

The same zero-first-variation argument applies to the [local curve fit](fitted-orbit.md). Its scalar weights depend only on dot products of planar quantities, unchanged to first order by normal variations. The predicted and corrected integrals are exact on the harmonic variation. In the local-error and stability argument there, the defect factor can consequently be taken as $\delta^2$ near these equilateral rotations.

## Reproduce the measurements

Run at the repository root. These programs use standard Python libraries.

```sh
python3 -B scripts/curve_lab.py
python3 -B scripts/spin_step.py
python3 -B -m unittest discover -s scripts -p 'test_pair_spin_step.py'
```

Let $G=1$ and all three masses be one. Place $A=(1/2,\sqrt3/2,0)$, $B=(0,0,0)$ and $C=(1,0,0)$. Set $v_A=\sqrt3(-\sqrt3/2,1/2,\delta)$, $v_B=0$, $v_C=\sqrt3(0,1,0)$. One length unit represents 1,000 km. At $2\pi/\sqrt3$ report the largest norm of the three relative position vector errors. The last row measures the [moon relative to its planet](kepler-comparison.md) after one nominal inner orbit.

| Launch | Spin estimate | Local curve fit | Hermite 6 | Hermite 4 | Kepler split |
|---|---:|---:|---:|---:|---:|
| 0.1% push | **0.291 mm** | 0.800 mm | 38.1 cm | 101 m | 44.9 km |
| 0.2% push | **1.16 mm** | 3.20 mm | 38.1 cm | 101 m | 44.9 km |
| 1% push | **2.91 cm** | 8.00 cm | 38.0 cm | 101 m | 44.9 km |
| 10% push | 2.64 m | 7.89 m | **26.2 cm** | 96.2 m | 41.3 km |
| Circular moon launch | 0.262 mm | 1.05 mm | 38.1 cm | 101 m | **0.349 μm** |

For the 0.1% push with a 1% high frequency estimate the miss grows to 35.6 cm. Setting the fit frequency to zero gives 19.84 m. Refining the fitted grid from 32 to 64 to 128 steps gives 3.99 mm, 0.291 mm and 0.0178 mm. When the rate is uncertain, test a second step size and another solver.

Both fits and both Hermite implementations take 64 steps. The spin rule uses 67 gravity samples including final velocity. The [other three](fitted-orbit.md) use 65, 67 and 65 respectively, each additionally evaluating the time derivative of each pull. The [SABA3 split](kepler-comparison.md) uses 63 kicks and 128 Kepler solves. This comparison holds neither runtime nor operation count fixed. The split is designed for a hierarchy, which the equal triangle lacks.

The [reference](../scripts/gap_benchmark.py) integrates the Cartesian equations separately by degree-24 Taylor series in 60-digit arithmetic. The experiments start from floating-point data and return floating-point positions. Refining the reference from 48 to 64 steps changes the measured positions by less than $10^{-7}$ m in the checked examples. This is a convergence check, not a certified error interval. No measurements or extra forces enter.

**Portable comparison data.** The browser recomputes the two fitted trajectories. The build recomputes all 108 Hermite and Kepler errors and compares them with the [recorded run](../examples/orbit-errors.json) before embedding those recorded values. This avoids changes in the HTML from last-bit differences in platform math libraries. The check uses a relative tolerance of one part per million or an absolute tolerance of $10^{-7}$ m, whichever is larger. Comparisons near the rounding floor can vary by more than their displayed digits. To intentionally refresh the data after reviewing a new run, use `python3 -B scripts/curve_lab.py --save-comparisons` followed by `just paper`.

## What was known?

[Störmer–Cowell and Numerov integration](https://user.it.uu.se/~perl/ODE_07/NumODEsbook.pdf#page=143), [trigonometric fitting](https://www.cs.purdue.edu/homes/wxg/selected_works/section_10/014.pdf), [explicit fitted Numerov methods](https://www.sciencedirect.com/science/article/abs/pii/S0168927406002236) and [normal vibrations of rotating formations](https://www.ceremade.dauphine.fr/~fejoz/Articles/flow.pdf#page=16) have precedents. The proposed contribution for review is the particular explicit update with its launch, the all-vertical-modes criterion and the joint nudge and frequency-error estimate. We have not established historical priority. [Lean](../formal/README.md) checks selected algebraic identities. The ODE argument, convergence proof and simulation comparisons are separate.
