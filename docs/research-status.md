# What changed after the mathematical review?

[Issue 3](https://github.com/Hendler/threebody/issues/3) raised the questions below. Its machine-generated assessment is a source of suggestions. Historical priority and independent mathematical review are still open. The [prior-work notes](three-body-history.md) distinguish earlier results.

## Results worth testing

| Question | Answer and scope | Reproduction |
|---|---|---|
| When is a fourth mass identifiable? | [Two relative acceleration vectors](triangle-detector.md) uniquely determine one off-plane mass and its position except at three equal distances. One ideal kick and a jerk jump cover that case. | `python3 -B scripts/detector_lab.py` |
| When can one spin rate follow every vertical nudge to first order? | [Exactly when all distances are equal](spinning-triangle.md) for the specified numerical rule at planar relative equilibria. | `python3 -B scripts/curve_lab.py` |
| Can we guarantee who lands in the middle? | [Mass and angle theorem](first-syzygy.pdf) for release from rest. The fixed-ranking criteria hold up through the inverse-square potential. For stronger singularities every ranking permits a binary first event. | [Proof](side-order.md) and [simulator](https://hendler.github.io/threebody/#lineup) |
| Is there really one collision? | [Exactly one offset](lineup-certificate.md) inside an interval of width $10^{-11}$, now [extended to a window of width $0.00002$](lineup-shortcut.md). First-lineup separation is proportional to squared offset error within explicit, different bounds on the two sides. | `python3 -B scripts/certify_lineup.py` |
| Can the longest edge of a simplex change before it flattens? | [Yes](side-order.md#four-or-more-bodies), even arbitrarily early with equal masses in every dimension from three on. The shortest can also change. | [Cartesian checks](../scripts/test_pair_extremes.py) |
| When does one push win at every margin for every budget? | [Exactly in spatial dimensions one through four](steering.pdf), for a round Gaussian with free or common oscillator evolution and accessible optimal time. From five on, a finite example beats it by over 3% relative at a demanding margin. The zero-margin optimum survives. | `python3 -B scripts/focus_dimensions.py` |
| Which way does weak gravity move the optimum? | [First-order formula](weak-gravity.md) for any fixed finite observation window containing the free optimum in its interior. At unit strength numerical evaluation favors an inward component and earlier observation. | `python3 -B scripts/focus_perturbation.py` |
| Can a single smooth field hide the spin? | [Yes](masking.md#one-smooth-field-shared-by-both-trials), in the stated experiment. The cubic leading cost survives. A bound on spatial slope can raise its coefficient. This is a common prescribed acceleration field. | [Tests of examples](../scripts/test_pair_tetrahedron.py) |
| How many distance derivatives decide the future? | [Seven can be necessary](tetrahedron.md) for a noncoplanar four-body system. Seven suffice within the specified symmetric family. The general written upper bound is 683. | [Cartesian series checks](../scripts/test_pair_tetrahedron.py) |
| How slowly can a spatial triangle precess? | [Sharp rate](precession.pdf) at fixed masses, angular momentum and both extreme lengths. Isolated straight crossings have a smooth continuation. | [Geometric proof](turning-plane.md) |

## Work that remains open

- Bound the effect of position uncertainty, partial observations and finite actuator duration on the [fourth-body detector](triangle-detector.md). Establish what can still be inferred with several perturbers.
- Determine the sharp derivative cutoff for arbitrary positive masses and noncoplanar tetrahedra.
- Certify the weak-gravity numerical coefficients, study large observation times and solve the optimum at finite coupling. Find the exact budget and margin boundary for each dimension above four.
- Classify the collision set outside the wider certified window. A local uniqueness result does not settle the rest of the family.
- Extend the [Lean checks](../formal/README.md) through calculus, spectral comparison and interval integration. File-based rational checks still use executable evaluation. The main analytic results are written proofs.

## Rebuild

Run `just paper` for the one-page notes and lab, `just manuscripts` for the three longer drafts and `just proof` for Lean. Use `python3 -B -m unittest discover -s scripts -p 'test_pair*.py'` for regression tests. See the [archive](../archive/README.md) for earlier software and the change to the Heaviside field.
