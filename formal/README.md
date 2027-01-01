# What Lean checks

Run `just proof` at the repository root using `just` and Lean 4.37.1 (pinned in [lean-toolchain](lean-toolchain)). The recipe uses one thread and only the Lean standard library. Build products go under `results/formal/`. If you use elan, the pinned compiler must be available or downloaded on first use. No Mathlib checkout is needed.

[Check.lean](Check.lean) prints the kernel axiom dependencies of each main theorem. Expected output contains only `propext`, `Classical.choice` and `Quot.sound`. The proofs are generic over algebraic structures, including linearly ordered fields with the indicated instances. They apply in particular to real coordinates.

## Finding a fourth body

[Detector.lean](Detector.lean) supports the [single-source detector](../docs/triangle-detector.md). `frequency` eliminates a common squared frequency. `edgeNormal`, `incidence`, `determinant` and `unique` establish the plane identities and intersection under the stated nonvanishing hypotheses. `coefficient` isolates one force coefficient. `jerk`, `tied`, `radialRelation` and `kickJump` check algebra used in the equal-distance cases. The proof of strict convexity for two planes, physical differentiation, reconstruction from a kick, error radius and numerical experiments are written or executable arguments.

## One new gravity evaluation per step

[OrbitStep.lean](OrbitStep.lean) checks the algebra of the [shifted Numerov recurrence](../docs/spinning-triangle.md). The three-sample forecast has an error equal to the change in oscillator residual. It reproduces a sinusoid plus a constant. With harmonic positions and the specified weight identity, the shifted update and reconstruction give the exact next position. `launchDefect` factors the leading first-step error coefficient for a vertical mode. These checks leave the oscillator relation, Taylor expansions, velocity recovery, convergence, geometry and experiments as separate arguments.

## Fitting a turning pull

[Curve.lean](Curve.lean) checks four algebraic steps for the [spinning triangle](../docs/spinning-triangle.md). `curvature` checks the contraction after differentiating the force. `bestFit` proves strict minimization of the squared mismatch. `vertical` gives the quadratic change of a dot product under normal perturbations, and `oscillator` reduces the difference of the vertical accelerations to the common oscillator given equal coefficients. The variational equation, exact integration identities, numerical order and benchmark are outside the Lean proof.

## Tiny differences between large pulls

[Tide.lean](Tide.lean) checks the algebra behind the [symmetric formula](../docs/symmetric-tide.md). `polarization`, `symmetric` and `blend` recover the force difference component by component. `constants`, `rayMaximum` and `twoBound` support the factor-of-two bound. `otherBlend` gives an explicit polynomial counterexample to that bound for every other fixed weight. The proof still requires geometric norm identities and nonzero denominators. These checks do not establish floating-point accuracy or the order of the [fitted orbit solver](../docs/fitted-orbit.md).

## First lineup

[One page](../docs/first-lineup.pdf) · [Mass proof](../docs/side-order.md) · [Angle proof](../docs/shape-order.md) · [Numerical enclosure](../docs/lineup-certificate.md)

[Lineup.lean](Lineup.lean) checks the following steps of the argument.

| Theorems | Scope |
|---|---|
| `medianRate`, `fromForces`, `tie` | The area-normalized gap derivative, the two forms of the median torque, and its coefficient at a tie. |
| `sign`, `both`, `growing` | Torque signs given an ordering of the force coefficients and masses. The kinematic identity then gives a positive rate when angular momenta have the prescribed signs. |
| `noTie`, `endpoint` | The mean value property and derivative sign hypotheses imply a strictly positive gap ratio, even if the derivative signs only hold on the open interval. At a lineup two nonzero parallel arms have nonzero dot product. |
| `factors`, `binary`, `bracket` | The area and dot product factorization used by the interval check. Collinear side sums plus a tied maximum and positive perimeter force a binary. Given intermediate values and a strictly shortest AB, opposite signs force an interior AB collision. |

[Audit.lean](Audit.lean) adds `injectiveStep` for the two-dimensional kernel of the collision argument. If a segment-average Jacobian has nonzero determinant and sends a displacement to zero, both components of the displacement vanish. `separation` eliminates the event time shift to give the quadratic separation identity before division by the nonzero ray determinant. `fourMoment` proves the strict four-dimensional angular moment deficit given the centered spherical moment formula and two moment inequalities.

The written proofs supply the differential equations, mean value theorem, continuity through the endpoint, finite time, collision exclusion and necessity constructions. Lean does not run or certify the Python interval integrator.

## Three bodies, two arrows

[Finite-time optimum](../docs/focus.md) · [Initial shape response](../docs/shape-response.md) · [Matter waves under gravity](../docs/triangle-wave.md)

[Focus.lean](Focus.lean) checks the optimal variances, threshold transformation, scalar ratio and contrast inequalities, the split of the six singular values into two groups and the three-dimensional moment estimate. `shapeMoment` takes moment identities and the cost and Cauchy–Schwarz inequalities as hypotheses. Spectral comparison, integration, analytic concavity, quantum evolution and the gravitational estimates are written arguments.

[Shape.lean](Shape.lean) proves eleven algebraic statements for the shape experiment.

| Theorems | Scope |
| --- | --- |
| `disk`, `pairPhase` | The Gram determinant gives the disk constraint. The linear combination of squared distances gives the stated phase. |
| `kick`, `response`, `rightKick` | Derivatives of size and the two unnormalized shape components for the averaged push. Given the quotient rule, dilation cancels. The rightward push increases horizontal shape velocity at every interior point. |
| `identify`, `determinant` | Recover the two coefficients by solving for the two mean rates. The matrix has positive determinant under the stated second-moment inequalities. |
| `crossBlock`, `leastCost`, `speedLimit` | The trace inequality, the minimum cost and its equality conditions. Given the integrated rate for the right half of the disk, the speed limit is sharp. |
| `springs` | The covariance identity and determinant for the spring flow, before division by the scale. |

The proof of the bound for arbitrary measurable regions uses spatial averaging and the continuity equation in [the written argument](../docs/shape-response.md#proof-for-the-entire-distribution). The calculus, uniformity of the shape disk, integral over a half-disk, treatment of collisions and quantum correspondence for the oscillator are external to Lean.

[Wave.lean](Wave.lean) proves seven statements. `kineticSplit` checks the center and relative energy decomposition, `sideIdentities` covers the geometry, and `interference` expands the squared amplitude. `eventError` controls a probability difference from component norms. `roundBound`, `oneCycle` and `firstPeak` propagate the stated bounds to the rounded sine and the separation at its first peak.

[WaveCheck.lean](WaveCheck.lean) separately executes exact arithmetic on [the coefficient file](../examples/triangle-wave.json). It builds integer residual numerators using the cosine law, integrates the half-domain using a binomial tail, and applies rational bounds on the remaining integrals. A small pole symmetry example uses `decide +kernel`. The rational integrations and file parsing remain executable `#guard` checks. They verify the overlap interval and residual budget for these particular states. The [independent Python implementation](../scripts/triangle_wave.py) uses a different half-domain formula and cosine identity. The operator domain, integration formulas, series tail and unitarity argument are in [the written proof](../docs/triangle-wave.md). The executable checks and the analytic arguments are distinct from the kernel-checked algebraic theorems.

## Three bodies, one moving plane

[Mathematical proof](../docs/turning-plane.md) · [Plane.lean](Plane.lean) · [One page](../moving-plane.pdf)

| Theorems in `PairMotion.Plane` | What the kernel checks |
|---|---|
| `sideLaw`, `recover` | Subtracting two body accelerations gives the side equation. Two sides and a weighted center recover a vertex. Each scalar identity applies to any spatial component and cyclic labeling. |
| `normalSquare`, `nodeNumerator` | Given $q\cdot n=0$ and $q\cdot\dot n=-v\cdot n$, a body's contribution to the precession numerator is a square. Its contribution to the intersection direction projects as claimed. A triple product gives the angular numerator. |
| `diameterBound`, `oneWay` | The weighted moment of three projected coordinates within $[-D/2,D/2]$ has square at most $MD^2 S/4$. With the rate equation and strict positivity hypotheses this gives $\dot\phi>0$ and $MD^2\dot\phi\ge4J$. |
| `massBound`, `crossing` | Ordered projections and zero mean normal velocity imply the sharper mass-dependent inequality. The straight-line scalar identities imply $I\dot\phi=J$. |

The physical assumptions, differentiation, conservation, choice of coordinates, sorting, extension of the normal through a lineup, sharp examples and time integration are in the mathematical proof. Lean checks the algebraic implications. It does not certify the orbit integrator or the browser.

[`Mass.identifiable`](Mass.lean) checks the necessary and sufficient condition for side accelerations to identify the three masses, for any collection of coordinates and times. `Mass.radiusBound` checks the scalar inequality for the mass error given the least-squares decomposition. [The inverse problem](../docs/weighing.md) explains that decomposition, sharpness, the geometric exceptions and the assumptions behind the three-frame estimates.

## How many range comparisons survive errors?

In the [lunar laser test](../docs/laser.md), each row lists two absolute misses. [`Range.worstCount`](Range.lean) proves a tight bound over any finite list. If each miss can change separately by at most $b$ while remaining nonnegative, the first model must win at least as many times as its lead exceeds $2b$. The proof also constructs a simultaneous choice of misses attaining the count, with ties excluded.

[Grasse.lean](Grasse.lean) separately runs an executable `#guard` check on the 963 CSV records. It converts round-trip ticks and millimetre predictions to integer units of $1/(2\times 10^{13})$ metres and checks both starting rules at six allowances, including the two majority transitions. This calculation uses the archived numbers. The theorem takes bounds as hypotheses. Neither check establishes a real-world error allowance or certifies the original orbit calculation.

In the [two-station test](../docs/planets.md), [`Range.rangeSwap`](Range.lean) checks a different statement. The largest change in absolute error over every possible common measurement equals the distance between the predictions. A second `#guard` in [Grasse.lean](Grasse.lean) reads [1,094 paired ranges](../examples/lunar-ranges.csv) in integer micrometres. It checks that the largest change across the two sources with monthly starts is between 26 and 27 mm.

## How much do the 21 omitted interactions matter?

[The derivation](../docs/omission.md) bounds the change in the 3D Earth-to-Moon vector during the first day from identical starting data. This comparison uses only Newtonian point masses.

- [`Omission.pairContribution`](Omission.lean) collects the two contributions from each omitted pair to one component of the fourth derivative. `Omission.shortArc` eliminates the unknown constants from the two integral estimates to obtain the finite-time bound.
- [Enclosures.lean](Enclosures.lean) reads the initial data as exact decimals. Its executable checks cover all 24 starts, including separation along straight paths, the bounds on accelerations and their sensitivities, and the common limit below 4 µm. [Python](../scripts/omission.py) repeats the checks with rational arithmetic.

The calculus and the argument that both solutions stay in their enclosures are in the written proof. These checks give no bound for the extended model with shape and relativity, for numerical integration, or for absolute accuracy against the Moon.

## The best constant acceleration for a group

[Shared.lean](Shared.lean) treats every point in a closed three-dimensional ball and every choice of a single acceleration vector. It normalizes the source distance and the field magnitude at the center to one. The radius $r$ is between zero and one, excluding one. The vector and squared relative error are scaled by $1+r^2$ and $(1+r^2)^2$, respectively.

- `Shared.scoreIdentity` checks the Euclidean expression for the scaled squared error.
- `Shared.axialIff` reduces the whole ball to two endpoints for **every** multiple of the central field. `Shared.centerIff` gives the exact worst error $2r+r^2$ for the unscaled center. `Shared.upper` gives the bound for the optimal multiple. These statements use squared errors scaled by $(1+r^2)^2$.
- `Shared.lower` uses both axial endpoints to prove a lower bound with a penalty for every different vector. `Shared.minimax` and `Shared.unique` prove the sharp threshold and uniqueness.

The [historical review](../docs/shared-gravity-history.md) connects the endpoint problem to Pólya's scalar minimax rule. Lean checks the mathematics. Attribution comes from the cited literature.

The [derivation and observation test](../docs/jupiter.md) explain the physical units and the application to Jupiter's moons. The result controls instantaneous relative error in the field of one point source. The catalogue selection, light travel, dynamics and replay are separate calculations.

## Four readings and one push

[Proof with calculus](../docs/four-readings.md) · [Physical assumptions](../docs/pulse-physics.md)

| Theorem in `PairMotion` | Checked statement | Inputs supplied separately |
|---|---|---|
| [`pulseLaw`](Pulse.lean) | A radial velocity kick gives a projected jump $2k\omega$. | The one-sided product rules and continuity of the other transverse accelerations. |
| [`twoRates`](Pulse.lean) | Two distinct fractional kick rates separate both unknown projections uniquely. | The measured angular derivative and curvature jump give the two linear equations. |
| [`mixedJump`](Pulse.lean) | The diagonal and off-diagonal jumps determine the unknown radial acceleration changes and a mixed position-velocity dot product. | [The product rule and anchor reconstruction](../docs/pulse-physics.md#reconstruction-from-squared-distances) supply the equations and invert the spatial basis. |
| [`FourReadings.minimax`](FourReadings.lean) | Given a bounded extremal with two contacts, the four-reading estimator achieves the specified error and every estimator on the entire normalized record has at least that worst-case error. | The normalized observation inequality below. |
| [`FourReadings.tailBound` and `momentPulse`](Moment.lean) | A pointwise tail inequality, the matching minimax certificate for any response in the short-push moment envelope, and equality of its estimator to the one using only the second moment. | Integrating the pointwise inequality with the pulse weights gives `MomentShape`. |
| [`FourReadings.momentDirection`](Direction.lean) | A rule that always distinguishes the two specified opposite rates from the full normalized record exists if and only if their magnitude strictly exceeds the sharp radius. Equality is ambiguous. | The independent magnitude information and the same moment-envelope hypothesis. |
| [`FourReadings.shortPulse`](ShortPulse.lean) | The impulse and every rectangle of normalized half-width $0\le d\le1$ fit the envelope and have sharp error $s$ at offsets $s\pm1$. | Supply the positive root $s^2=3+d^2$. |
| [`FourReadings.longPulse`](LongPulse.lean) | The algebraic equations for a long rectangular pulse imply the minimax result, including the bound between sample times. | The existence of the scalar root follows by continuity and monotonicity in the proof. |
| [`Perfect.minimax`](Perfect.lean) | The sharp error for the complete exact curvature record during a flat pulse is $M\delta/k$. | Recovering curvature from a perfect continuous angle record, and realizing the constant-angle histories by physical forces. |
| [`Camera.fiveBlind` and `Camera.sixSigns`](Camera.lean) | Exact integer recurrence, validity and coverage of the five examples and their reflections for every selection of up to five frames. The six-frame weighted score gives the right sign under the stated noise and residual bounds. | [The camera proof](../docs/camera.md) gives the truncated powers, interpretation of the coefficients, argument for adaptive sampling and integral bound on the residual. |

### How the data enter Lean

Write $h=(3\epsilon/M)^{1/3}$, $x=t/h$, $s=k\omega/(Mh)$ and $Y=|T|/h$ for the normalized absolute push time. The function `Record` supplies a pair of observations at $\pm x$, in units of $\epsilon$, for each $x$ on the window. A common baseline cancels. The normalized contrast is the positive-time reading minus the negative-time reading. The Lean predicate `compatible` requires that it differ by at most 2 from

$$
sQ(x)+m x+x^2 q(x),\qquad Q(x)=3x^2+3\mathbb E Y^2-3\mathbb E(Y-x)_+^2.
$$

Here $m$ is free, $q(0)=0$ and $q$ is 1-Lipschitz. Each angle error is at most 1 after scaling. Integrating the odd part twice gives $Q=6Z+6x\mathbb E Y$ in the normalized notation of the proof. The extra linear term is absorbed into $m$. With $r_o$ the odd part of the physical residual,

$$
q(x)=\frac{2h^2}{\epsilon}\int_0^1(1-z)r_o(hxz)\,dz.
$$

Its Lipschitz constant is at most $2Mh^3\int_0^1(1-z)z\,dz/\epsilon=1$. For $u=s-1$ and $Y\le u$, apply `tailBound` when $x\le Y$ and the zero tail otherwise. Averaging gives `MomentShape` with $D=3\mathbb E Y^2$.

The theorem `Sharp` pairs an upper bound for the specified estimator with a lower bound against **every function of the full record** on the central window. Its lower example uses $q(x)=\pm x$ and the same zero record. The proof note realizes those examples by actual angles with errors bounded individually and supplies the extension beyond that window. The integral reduction, sample necessity, general unimodal profile argument, continuous dynamics, floating-point computations and browser are outside the Lean proof.

## Passive motion and forecast bounds

| Theorem in `PairMotion` | Checked statement | Inputs supplied by the mathematical argument |
|---|---|---|
| [`oneBit`](OneBit.lean) | Among three families of 3D positions and velocities with identical position and velocity Gram matrices and symmetric mixed data, two entire mixed matrices coincide. Arbitrary labels, including degenerate configurations. | [Newton's law and the cosine rule](../docs/pair-motion.md) convert exact distance data into these dot products. Orthogonal equivalence and uniqueness give the statement about future distances. |
| [`spinSplit`](Spin.lean) | The edge derivative recurrences give the stated table through order five for the triangle with masses 1, 4, 1. Coordinates are doubled, so squared-distance derivatives are scaled by four. | The product and chain rules give the recurrences and inverse-cube derivatives. |
| [`maskCost`](Mask.lean) | The three linearized edge equations with right hand side $(0,-2\sqrt3,8\sqrt3)$ admit controls for both spins of norm at most $B$ precisely when $B\ge\sqrt3$. | [The analysis](../docs/masking.md) relates these equations to the full trajectories, including the remainder estimates and existence of exactly matching paths. |
| [`forecastFloor`](Forecast.lean) | The quadratic shifts respect the scalar acceleration budget and any single prediction misses at least one of the two proposed distances by the claimed amount. | [The dynamics](../docs/forecast.md) allow both inputs and the paths stay separated. |
| [`forecastCeiling`](Forecast.lean) | The assumed displacement inequality and the triangle bound imply the stated upper bound. | Damping, integration and the force sensitivity estimate give the displacement inequality. |

The proof of `oneBit` uses [linear dependence in three coordinates](Dependence.lean) and [an affine squared norm](Four.lean). [Separation.lean](Separation.lean) promotes a pointwise tie of three biadditive maps to a tie of entire maps. [OneBit.lean](OneBit.lean) applies it to sums indexed by finite lists of labels. This avoids choosing random projections or assuming a generic configuration.

Lean does not certify the numerical solvers, the asymptotic estimates or experimental data.
