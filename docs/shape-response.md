# How fast can a push change the odds?

[Sharp finite-time result](focus.md) · [Steer a cloud](https://hendler.github.io/threebody/#response) · [Python](../scripts/shape_response.py) · [Lean](../formal/Shape.lean) · [Gravity and interference](triangle-wave.md)

Give three particles a push. We care about the chance that **AC is shorter than BC**. Every triangle starts as likely as its mirror with A and B exchanged. Which push biases the odds fastest?

For the round cloud and the class of pushes below, pull A toward C and push B away from C with equal stiffness. Let C recoil. This gives the largest possible initial increase in the chance of AC being shorter. **Even if we could choose a different question about triangle shape, we could do no better.** This is an instantaneous bound. Its units are probability per unit time.

## Two ways to draw two arrows

For positions $A,B,C$ in ordinary 3D, the simulation draws $A-C$ and $B-C$. For equal masses it is convenient to take two linear combinations, the Jacobi vectors

$$
X=\frac{A-B}{\sqrt 2},\qquad Y=\frac{2C-A-B}{\sqrt 6},
\qquad z=(X,Y),\qquad R^2=|X|^2+|Y|^2.
$$

Along with $(A+B+C)/\sqrt3$ this is an orthogonal transformation. The center travels freely for forces between pairs. The relative energy in unit masses is $H=(|p_X|^2+|p_Y|^2)/2+V$. [The other basis and arbitrary masses](triangle-wave.md#one-hamiltonian) give the same mechanics. The six entries of $z$ are the coordinates of two arrows in 3D.

Put $a=BC$, $b=AC$, $c=AB$ and $L=a^2+b^2+c^2=3R^2$. Ignore overall size and orientation for the question about **shape**. The two coordinates of the shape disk are

$$
d=(x,y)=\frac{(2X\cdot Y,\,|Y|^2-|X|^2)}{R^2}
=\frac{(\sqrt3(a^2-b^2),\,a^2+b^2-2c^2)}{L}.
$$

- The center is equilateral. The right half means C is nearer A.
- $1-|d|^2=4|X\times Y|^2/R^4$. On the rim the three points lie on a line. A triple collision has no shape.
- At a fixed $R$ the squared lengths are $R^2(1+(y+\sqrt3 x)/2)$, $R^2(1+(y-\sqrt3 x)/2)$ and $R^2(1-y)$. Every disk point describes a possible triangle.

Dropping size and orientation here defines the observable. The 3D solver keeps both of them and the velocities.

## Sharp bound for a round cloud

Use three **distinguishable** unit masses and $\hbar=1$. Suppose the initial density is $f(z)^2$ with $f$ real, radial in all six coordinates, normalized, smooth and rapidly decreasing with its derivatives. A classical ensemble starts at rest. Its quantum counterpart starts in the wave $f$. Consider all pushes of the following form for real symmetric $6\times6$ matrices $S$.

| Classical | Quantum |
| --- | --- |
| Add velocity $Sz$ at position $z$. | Multiply $f$ by $\exp(i z^\top S z/2)$. |
| Added kinetic energy $\mathbb E\lVert Sz\rVert^2/2$. | Same added energy, since $f$ is real and the two gradient terms are in quadrature. |

These are the linear velocity changes produced by quadratic potentials applied as instantaneous impulses. Fix $k^2=\mathbb E|Sz|^2/\mathbb E R^2$. For a fixed starting cloud that fixes the cost. Let $P_D(t)$ be the chance of a shape in any fixed measurable region $D$ of the disk at time $t$. Both models obey

$$
\boxed{|P_D'(0)|\le\frac{4k}{\pi}.}
$$

For $D=\{x>0\}$ the following phase attains the positive bound.

$$
\boxed{\Phi_* = k X\cdot Y =\frac{k}{2\sqrt3}(a^2-b^2).}
$$

In ordinary coordinates the gradient of this phase adds velocities

$$
(\Delta v_A,\Delta v_B,\Delta v_C)
=\frac{k}{\sqrt3}(C-A,\ B-C,\ A-B).
$$

Their sum is zero. There is also a rule for **one triangle**, at any size and with any incoming velocities. The instantaneous change in the horizontal shape velocity is

$$
\boxed{\Delta\dot x=2k(1-x^2).}
$$

This follows from the shape velocity calculation below with $h=(k,0)$. The push already has the averaged form, so no orientation average is needed. It adds rightward velocity at every interior point. A triangle already moving left can still move left after the push. In the lab, **Try this push on one triangle** uses an equilateral start with side four in the Newtonian solver.

## Proof for the entire distribution

**1. The initial shape is uniform on the unit disk.** Radial symmetry makes $z/R$ uniform on the five-sphere. Use six independent standard normals to generate its direction. The fraction $|Y|^2/R^2$ is the ratio of one of two independent chi-squares with three degrees of freedom to their sum, hence beta with parameters $(3/2,3/2)$. Consequently $y$ has density $2\sqrt{1-y^2}/\pi$. Independently the cosine of the angle between $X$ and $Y$ is uniform on $[-1,1]$. Multiply that cosine by $\sqrt{1-y^2}$ to obtain $x$. The joint density is $1/\pi$.

**2. The first derivative is linear in $S$.** With initial position density $w$, the change in its time derivative from the push is

$$
-\nabla_z\cdot(w S z).
$$

Classically this is conservation of particles. In quantum mechanics the current $\operatorname{Im}(\bar\psi\nabla\psi)$ gains exactly $w\nabla\Phi$. A real position potential cancels from the density derivative. This argument covers pair springs and Newtonian attraction. [Regularity at collisions](#regularity-at-collisions) gives a justification for arbitrary measurable shape events.

**3. Only two coefficients matter.** Rotating both arrows together changes neither the shape nor the initial density. Thus $S$ and its conjugate by any simultaneous rotation give the same response for every shape question. By linearity average these conjugates. Each $3\times3$ block becomes its trace divided by three times the identity. Equivalently average over the 24 proper signed axis permutations. For

$$
S=\begin{pmatrix}A_0&B_0\\B_0^\top&C_0\end{pmatrix},\qquad
\bar S=\begin{pmatrix}\alpha-v&u\\u&\alpha+v\end{pmatrix}\otimes I_3,
$$

the two numbers are

$$
h=(u,v)=\left(\frac{\operatorname{tr} B_0}{3},\,
\frac{\operatorname{tr} C_0-\operatorname{tr} A_0}{6}\right).
$$

Here $\alpha=\operatorname{tr}S/6$. Differentiating $R^2$ and the two components of $R^2d$ along $\bar S z$ gives $2R^2(\alpha+h\cdot d)$ and $2R^2(\alpha d+h)$. Divide to get the **mean change in shape velocity at a given shape**

$$
\boxed{V_h(d)=2[h-(h\cdot d)d].}
$$

Dilation cancels. This is a statement about probabilities or conditional averages. Individual velocities from $S$ can differ from those from $\bar S$.

**4. Integrate the gain.** The field is tangent to the rim and $\operatorname{div}V_h=-6h\cdot d$. Thus the exact initial derivative of shape density is $6h\cdot d/\pi$. Every event satisfies

$$
P_D'(0)=\frac{6}{\pi}\int_D h\cdot d\,{\rm d}x\,{\rm d}y.
$$

The largest increase comes from the half-disk pointing along $h$. Rotate axes, then integrate $\int_0^1 2x\sqrt{1-x^2}\,{\rm d}x=2/3$. This gives $4|h|/\pi$. The particular event $x>0$ gains $4u/\pi$.

**5. Check the cost and equality.** Radial symmetry gives $\mathbb E zz^\top=(\mathbb E R^2)I_6/6$. Projection onto the spatially averaged matrices is orthogonal in the Frobenius inner product, so

$$
k^2=\frac{\|S\|_F^2}{6}=\alpha^2+|h|^2+\frac{\|S-\bar S\|_F^2}{6}.
$$

For $x>0$ the fastest increase requires $u=k$, $v=\alpha=0$ and $S=\bar S$. Its quadratic phase is precisely $\Phi_*$. The fastest decrease reverses the signs. The bound concerns this cost and this class of pushes. It gives no bound on arbitrary nonlinear phases or on late-time probability rates.

## What survives beyond a round cloud?

The two-number reduction needs only invariance of the starting **position density under common 3D rotations**. It allows preferred shapes and correlations between size and shape. With an existing current, take the difference between the initial derivatives with and without the push. For a shape density $\rho$, that difference is

$$
\delta\dot\rho=-\operatorname{div}_d(\rho V_h).
$$

The identity holds weakly, by testing against smooth shape functions. The special constant $4/\pi$ used a uniform disk. It need not hold here.

**Recover a push from two mean changes.** Write $Q=\mathbb E[dd^\top]$. The change in the initial velocity of the centroid of the disk distribution is

$$
\delta\frac{{\rm d}}{{\rm d}t}\mathbb E[d]=2(I_2-Q)h.
$$

If some positive probability is away from the rim, $\operatorname{tr}Q<1$, so $I_2-Q$ is positive definite. Solve a two-by-two system for $h$. In the uniform case $Q=I_2/4$, so $h$ is two thirds of that change. This proves that two numbers are also necessary in the linear sense. A single scalar linear measurement has a kernel. The inference uses an instantaneous derivative and a known initial distribution.

**Make it as cheaply as possible.** Put $b_*=\mathbb E[R^2d]/\mathbb E R^2$. The cost of adding the velocity field, divided by mean squared radius, has the decomposition

$$
\frac{\mathbb E|Sz|^2}{\mathbb E R^2}
=|h|^2-(h\cdot b_*)^2+(\alpha+h\cdot b_*)^2+
\frac{\mathbb E|(S-\bar S)z|^2}{\mathbb E R^2}.
$$

The cross term with $S-\bar S$ vanishes by rotation averaging. Thus set $\alpha=-h\cdot b_*$ and $S=\bar S$. This minimizes the squared change in velocity. With a pre-existing current, energy also has a term linear in the added velocity. [The Python module](../scripts/shape_response.py) implements `project`, `velocity` and `optimal`.

**Why the first instant matters.** A uniform dilation has $h=0$ and the same initial shape response as doing nothing. A simultaneous deformation that stretches one spatial axis while shrinking another can also have $h=0$. These can have different effects later. [The tests](../scripts/test_pair_shape.py) compare a full matrix to a two-number substitute on 24 orientations. They verify agreement of the initial derivatives and exhibit disagreement after a short gravity step.

**More than three bodies.** For $n$ particles use $n-1$ mass-weighted Jacobi columns in a $3\times(n-1)$ matrix $Z$. Normalize the Gram matrix $D=Z^\top Z/\operatorname{tr}(Z^\top Z)$. For a symmetric linear velocity change in the full space, let $K$ be the symmetric matrix of spatial block traces divided by three. The same averaging gives mean increment $ZK$. Differentiation gives

$$
\delta\dot D=K D+D K-2\operatorname{tr}(KD)D .
$$

The trace part of $K$ again cancels. At most $n(n-1)/2-1$ coefficients control the first change of Gram shape probabilities under these hypotheses. For four or more bodies a configuration and its mirror image can have the same Gram matrix. Use this version for observables that ignore handedness. The two-number result for triples uses no assumption about planarity of the motion.

## Exact motion for three pair springs

To compare the full time courses, the first experiment uses $V=(a^2+b^2+c^2)/6=R^2/2$. Every pair interacts. Each relative component is a unit-frequency oscillator. The initial position density is $\pi^{-3}e^{-R^2}$ and the quantum wave before the push is its positive square root. Use the two-number matrix $\bar S$ with $\alpha=0$.

Write $c_t=\cos t$, $s_t=\sin t$. Draw $z_0$ and $\xi$ independently from six-dimensional centered normals of covariance $I_6/2$. The exact classical position sample is

$$
z(t)=(c_t I_6+s_t\bar S)z_0+\nu s_t\xi.
$$

Here $\nu$ controls the initial random momentum around the push. The browser starts with $\nu=1/2$. With $\nu=1$ this is also the **exact quantum position law**. Indeed the Gaussian Wigner function starts proportional to $\exp(-|z|^2-|p-\bar S z|^2)$ and follows the classical flow for a quadratic Hamiltonian. This equivalence is established [quadratic Wigner dynamics](https://arxiv.org/abs/quant-ph/0304087). A difference caused by choosing different spreads is insufficient to distinguish classical and quantum dynamics.

The covariance, up to an irrelevant scalar, has blocks $(1-B_y)I_3$, $B_x I_3$, $B_x I_3$, $(1+B_y)I_3$ where

$$
B(t)=\frac{2c_t s_t\,h}{c_t^2+s_t^2(|h|^2+\nu^2)}.
$$

For $\nu>0$ we have $|B|<1$. Integrate a centered Gaussian on each ray with volume $R^5\,{\rm d}R$ and divide by the isotropic value. Its determinant factor is $(1-|B|^2)^{-3/2}$ and the radial integral supplies $[(1-|B|^2)/(1-B\cdot d)]^3$. Therefore the density and chance displayed by the lab are

$$
\rho_t(d)=\frac{(1-|B|^2)^{3/2}}{\pi(1-B\cdot d)^3},
\qquad
\Pr(x>0)=\frac12+\frac{\arcsin r+r\sqrt{1-r^2}}{\pi},
\quad r=\frac{B_x}{\sqrt{1-B_y^2}}.
$$

To see the last formula, divide $X,Y$ by their positive marginal standard deviations. The sign of $X\cdot Y$ is unchanged. Their sum and difference are independent Gaussian vectors of component variances $2(1+r)$ and $2(1-r)$. Compare their squared lengths using the same beta distribution as before. The answer is its cumulative probability at $(1+r)/2$.

At $h=(1,0)$ and $t=0.5$ this gives **94.63%** for $\nu=1/2$ and **89.87%** for $\nu=1$. Both start at 50% with derivative $4/\pi$. The browser computes the probabilities directly. Colors are a logarithmic rendering of the densities, with one fixed range for both spring disks.

## Regularity at collisions

Here are sufficient conditions for the initial-rate claim, including events with nonsmooth boundaries. The estimates below concern exact dynamics. The [browser solver](../web/triangle.js) uses a fixed step and stops a trajectory when a close encounter gets too fast for that step.

**Quantum case.** A smooth rapidly decreasing wave with all derivatives rapidly decreasing remains in the operator domain after multiplication by the quadratic phase. For the Coulomb singularities see [the domain argument](triangle-wave.md#the-operator-and-the-domain). For springs the statement follows directly on Schwartz functions. A strongly differentiable wave in $L^2$ has density differentiable in $L^1$ by Cauchy–Schwarz. The continuity identity above therefore controls measurable events, including after mapping to shapes. No normal derivative on a collision set is required.

**Classical case.** Here is a direct estimate for the Newtonian force, to justify passing through arbitrarily close initial pairs. Let $w$ be a Schwartz probability density, initial velocity $Sz$, $A_t=I+tS$ and $\delta=\sqrt{|t|}$. We compare with transport by $A_t$. Cut off each pair force smoothly inside separation $\delta$. For example multiply it by a smooth function of separation over $\delta$ that vanishes below $1/2$ and equals one above $1$. Write $\Phi_t$ for the resulting map from starting position to final position, and $r_i$ for the three initial pair distances.

1. The force and its derivative have uniform bounds $O(\delta^{-2})$ and $O(\delta^{-3})$. The twice integrated equation of motion and its first variation give $\Phi_t-A_t z=O(t^2/\delta^2)$ and $D\Phi_t-A_t=O(t^2/\delta^3)$. For the latter let $M=\sup_{|s|\le|t|}\|D\Phi_s\|$. We have $M\le 1+|t|\|S\|+O(t^2/\delta^3)M$, so we can absorb the last term. The derivative error tends to zero. The map $A_t^{-1}\Phi_t$ is a global diffeomorphism by the contraction principle applied to its perturbation of the identity.
2. On $|z|\le |t|^{-1/4}$ the whole displacement is $O(|t|^{3/4}+|t|)=o(\delta)$. So if all $r_i>2\delta$ the cutoff and exact motions coincide. Initial mass with any $r_i\le2\delta$ is $O(\delta^3)$ because each pair separation has three coordinates and a bounded marginal density. The excluded tail has mass smaller than any power of $|t|$. Any convention after an actual collision affects the first derivative by zero.
3. On the same growing ball, the two errors in step 1 sharpen to $O(t^2\sum_i(r_i+\delta)^{-2})$ and $O(t^2\sum_i(r_i+\delta)^{-3})$ by the displacement bound. Write $T=A_t^{-1}\Phi_t$. The $L^1$ difference between the two transported densities is $\int \big|w(z)-w(Tz)\,|\det DT(z)|\big|\,{\rm d}z$. The integrand is bounded by a rapidly decaying weight times $|Tz-z|+\|DT-I\|$. Integrating the worst singularity uses $\int_0^1 r^2(r+\delta)^{-3}{\rm d}r=O(1+|\log\delta|)$. Outside the growing ball use the uniform bounds in step 1 and the decay of $w$. The total error for the smooth maps is $O(t^2(1+|\log\delta|))$.

Together with the exceptional mass $O(|t|^{3/2})$, this is $o(|t|)$ in total variation. Differentiating the linear transport gives $-\operatorname{div}(wSz)$. Its pushforward to shape has the same first derivative as the Newtonian motion. For the spring model the exact linear flow gives this statement immediately, including the independent centered Gaussian velocities in that example.

## Reproduce it

```sh
python3 -B scripts/shape_response.py --push 1 0 --time 0.5
python3 -B scripts/test_pair_shape.py
just proof
```

[Lean](../formal/Shape.lean) verifies the disk identity, impulse algebra, shape derivative after averaging, recovery of the two components, cost inequalities with equality conditions and the covariance calculation. The rotation average, continuity equations, differentiability and integrations are written arguments. The tests use 3D displacements, a separate six-coordinate Laplacian, numerical integration of both halves of the disk and the browser solver.

[Related work and priority](three-body-history.md) separates the established ingredients from the claims tested here.
