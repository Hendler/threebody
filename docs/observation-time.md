# How long can bounded errors hide the missing bit?

[Current three-body model](../README.md) · [Two-state proof](pair-motion.md) · [Experiment](../scripts/observation_time.py)

In the triangle example, making every sensor **32 times more precise** only halves the worst time needed to distinguish the two groups of motions, to leading order. The reason is that the signal starts at the fifth power of time.

## Problem

Fix three known positive masses, a dimensionless system of units and a nominal snapshot $w=(s,s',s'')$ with two distinct distance histories. Here $s$ contains the three labelled squared distances. Assume absolute errors of at most $\epsilon$ in **each of the nine** initial readings and in each later squared distance. The errors can vary arbitrarily within these bounds. We observe all three squared distances continuously for the theorem and at fixed intervals for the experiment.

For any true snapshot near $w$, call the smaller and larger possible values of the hidden scalar $b$ the low and high branches. There are many possible initial states on each branch when the measurements have errors. Let $T_*(\epsilon)$ be the supremum of durations for which **some** low-branch motion and **some** high-branch motion can generate the same observations, starting with the reported $w$. Our goal is to distinguish the branches. Uncertainty remains within each branch.

Write the difference of the **nominal** low and high squared distances as

$$
s_-(t)-s_+(t)=A t^n+O(t^{n+1}),\qquad a=\max_i |A_i|>0.
$$

The [derivative rule](pair-motion.md#three-bodies--which-measurement-distinguishes-them) gives $n=3,4$ or $5$. The sharp leading term for a fixed nominal snapshot is

$$
T_*(\epsilon)\sim (4\epsilon/a)^{1/n}\quad\text{as }\epsilon\downarrow 0.
$$

With an exact start and only the subsequent samples uncertain, the leading term is $(2\epsilon/a)^{1/n}$. The extra factor of two **inside** the root comes from the two possible starting positions shifting toward each other's future paths.

## Why the estimate is sharp

**1. Each endpoint changes by at most $O(\epsilon)$.** Use the four-vector Gram matrix $H_w(b)$ from the [proof](pair-motion.md). At the midpoint $\beta$ of its feasible interval of radius $r>0$, its least eigenvalue is $\mu>0$. The least eigenvalue is concave in $b$ because it is the minimum over unit vectors of their affine quadratic forms. Hence it is bounded **below** inside by the two chords $\mu(1-|b-\beta|/r)$, and **above** outside by their extensions.

A small change in $w$ changes the matrix by $O(\epsilon)$ uniformly in $b$ since the coefficient of $b$ is fixed and all nominal distances are positive. Testing on unit vectors gives the same bound on its least eigenvalue. The midpoint stays feasible, and the chord bounds pin each new endpoint within $O(\epsilon)$ of its old value. Both endpoints are physically realizable. This also covers repeated determinant roots.

**2. A late enough sample forces separation.** On a short common interval away from collision the reduced differential equation is smooth. A shift of $O(\epsilon)$ in initial state changes the distance rates by $O(\epsilon)$ uniformly there. Integrating, any candidate pair has gap

$$
d(t)=d(0)+A t^n+O(\epsilon t+t^{n+1}),\qquad \max_i|d_i(0)|\le 2\epsilon .
$$

Set $L=(4\epsilon/a)^{1/n}$. At $(1+\eta)L$ for fixed $0<\eta<1$, the component with $|A_i|=a$ exceeds $2\epsilon$ in absolute value for sufficiently small $\epsilon$. Even the largest adverse initial shift cannot hide it. No common observation then exists.

**3. Earlier readings can all agree.** Move the initial squared distances of the low and high branches by $-(1-\eta)\epsilon A/a$ and $+(1-\eta)\epsilon A/a$ respectively. Keep the six derivatives at their reported values. Step 1 ensures these perturbed snapshots have realizations. Up to $(1-\eta)^{1/n}L$, the leading gap in each component stays between $\pm2(1-\eta)\epsilon$. The remainder is uniformly $o(\epsilon)$, so the midpoint of the two traces fits both error budgets. Taking $\eta$ arbitrarily small proves the limit.

The limit is local to a fixed snapshot with $a>0$. It gives no uniform waiting time over all triangles. If the two histories coincide, distance observations cannot distinguish them. A fixed sampling interval eventually limits the resolution as $\epsilon$ shrinks.

## Reproduce the finite experiment

```sh
python3 scripts/observation_time.py
python3 scripts/observation_time.py --error 2e-8 --cadence 0.0001
```

The default bound is $2\times 10^{-6}$ and the cadence is $0.001$. The first two numerical columns are the first sample times when the two simulated error intervals on at least one edge are disjoint. The last column is the asymptotic prediction for the worst case with an uncertain start.

| First differing derivative | Exact start | One allowed shifted start per branch | Leading estimate |
|---|---:|---:|---:|
| Third | 0.010 | 0.012 | 0.011810 |
| Fourth | 0.043 | 0.051 | 0.049816 |
| Fifth | 0.103 | 0.118 | 0.118222 |

The shifted trials use the construction above with a small margin for floating-point roundoff. They exhibit particular delays. The finite experiment does not maximize over all possible shifts. The [tests](../scripts/test_pair_observation.py) check the leading vectors independently from Cartesian forces, repeat the default runs with half the integration step and compare the small-error estimates at $\epsilon=2\times10^{-10}$.

All three trials use masses $(1,2,1)$ and $G=1$. The third-order trial spins a right triangle with legs 1 and 2. The fourth-order trial starts on a unit equilateral triangle with velocity $(X-\sigma Y,\sigma X,X+\sigma Y)$ at each vertex $(X,Y,0)$, $\sigma=\pm1$. The fifth-order trial is the [sensor noise example](pair-motion.md#a-sharp-example-and-a-noise-limit). The [external acceleration experiment](masking.md) uses masses $(1,4,1)$ and perfect sensors.
