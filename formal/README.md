# What Lean checks

Run `just proof` at the repository root using `just` and Lean 4.37.1 (pinned in [lean-toolchain](lean-toolchain)). The recipe uses one thread and only the Lean standard library. Build products go under `results/formal/`. If you use elan, the pinned compiler must be available or downloaded on first use. No Mathlib checkout is needed.

[Check.lean](Check.lean) prints the kernel axiom dependencies of each main theorem. Expected output contains only `propext`, `Classical.choice` and `Quot.sound`. The proofs are generic over algebraic structures, including linearly ordered fields with the indicated instances. They apply in particular to real coordinates.

| Theorem in `PairMotion` | Checked statement | Inputs supplied by the mathematical argument |
|---|---|---|
| [`oneBit`](OneBit.lean) | Among three families of 3D positions and velocities with identical position and velocity Gram matrices and symmetric mixed data, two entire mixed matrices coincide. Arbitrary labels, including degenerate configurations. | [Newton's law and the cosine rule](../docs/pair-motion.md) convert exact distance data into these dot products. Orthogonal equivalence and uniqueness give the statement about future distances. |
| [`spinSplit`](Spin.lean) | The edge derivative recurrences give the stated table through order five for the triangle with masses 1, 4, 1. Coordinates are doubled, so squared-distance derivatives are scaled by four. | The product and chain rules give the recurrences and inverse-cube derivatives. |
| [`maskCost`](Mask.lean) | The three linearized edge equations with right hand side $(0,-2\sqrt3,8\sqrt3)$ admit controls for both spins of norm at most $B$ precisely when $B\ge\sqrt3$. | [The analysis](../docs/masking.md) relates these equations to the full trajectories, including the remainder estimates and existence of exactly matching paths. |
| [`forecastFloor`](Forecast.lean) | The quadratic shifts respect the scalar acceleration budget and any single prediction misses at least one of the two proposed distances by the claimed amount. | [The dynamics](../docs/forecast.md) allow both inputs and the paths stay separated. |
| [`forecastCeiling`](Forecast.lean) | The assumed displacement inequality and the triangle bound imply the stated upper bound. | Damping, integration and the force sensitivity estimate give the displacement inequality. |

The proof of `oneBit` uses [linear dependence in three coordinates](Dependence.lean) and [an affine squared norm](Four.lean). [Separation.lean](Separation.lean) promotes a pointwise tie of three biadditive maps to a tie of entire maps. [OneBit.lean](OneBit.lean) applies it to sums indexed by finite lists of labels. This avoids choosing random projections or assuming a generic configuration.

Lean does not certify the numerical solvers, the asymptotic estimates or experimental data.
