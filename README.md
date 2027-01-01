# Three bodies, two arrows

[**Open the 3D lab**](https://hendler.github.io/threebody/) · [**One-page paper**](academic_paper.pdf) · [**Find a fourth body**](https://hendler.github.io/threebody/#detector) · [First lineup](https://hendler.github.io/threebody/#lineup) · [Steer a cloud](https://hendler.github.io/threebody/#response) · [Change quantum phase](https://hendler.github.io/threebody/#quantum) · [Lean proofs](formal/README.md)

**One new gravity calculation per step.** Give a spinning equilateral triangle a small upward push. In 64 steps our largest miss after a turn was **0.29 mm across 1,000 km**, compared with **38.1 cm** for the sixth-order Hermite implementation here. Both used 67 gravity samples including startup and terminal velocity. Hermite also computed the rate of change of each pull.

[Try the 3D comparison](https://hendler.github.io/threebody/). Double the push from 0.1% to 0.2% of the relative speed. The miss grows about fourfold, to 1.16 mm. Overestimate the starting spin by just 1% and the original miss jumps to 35.6 cm.

**Why it works.** Two arrows locate all three bodies relative to one another. Their velocities and the moving center of mass complete the picture. As the triangle turns, we predict gravity from three recent samples and the spin rate set by the starting geometry. Evaluate gravity once at the predicted positions, correct the arrows and repeat.

**What we can prove.** Every small vertical push on the spinning equilateral triangle follows the same rhythm as the spin to first order. Our rule captures that entire first-order response. For a fixed time, the error is bounded by a constant times the squared nudge times the fourth power of the step size. For this algorithm to follow *every* vertical push to first order, all pair distances must be equal. Four bodies in a plane cannot meet that condition.

**Where another method wins.** For a 10% push, Hermite wins by about tenfold. In the star–planet–moon experiment a specialist Kepler solver wins. The benchmarks measure numerical errors against an independent calculation of the same Newtonian equations. They establish neither a runtime advantage nor improved accuracy against observations. Frequency fitting has a long history. The recurrence, its application and the sharp condition are research proposals awaiting independent review.

[Derivation and comparisons](docs/spinning-triangle.md) · [Force-only code](scripts/spin_step.py) · [Local fit without a known frequency](docs/fitted-orbit.md) · [Tiny gravity differences](docs/gap.md) · [Kepler split](docs/kepler-comparison.md)

## Can the triangle detect a hidden mass?

**Two relative acceleration vectors can locate one unseen point mass outside the triangle’s plane, unless all three corners are equally far from it.** We assume exact 3D measurements and known internal gravity. Each pair gives a plane through the source when its two distances differ. Three planes meet at one point. Two planes and the inverse-square law also suffice.

Try [the detector](https://hendler.github.io/threebody/#detector). Choose **Over the center** to see why acceleration alone cannot determine height. Enable **Kick A upward** to supply an extra measurement of the change in relative jerk. Then try **Near center** with pair error to see how the location bound grows.

[One-page detector note](docs/detector.pdf) · [Proof, accuracy and limits](docs/triangle-detector.md) · [Code](scripts/detector.py) · [OpenAI’s related tidal reconstruction preprint](https://github.com/openai/math/tree/main/preprints/Tidal-observation-and-steering-in-the-Newtonian-N-body-problem-December-29-2026)

## Predict a lineup without tracing the orbit

[One-page lineup paper](docs/first-lineup.pdf)

**Drop three bodies from rest. Who ends up in the middle?** Suppose BC starts longest, AC next and AB shortest. For positive point masses under Newtonian gravity, the answer is guaranteed to be A for every such triangle exactly when **B weighs at least as much as A**.

[Try the drop](https://hendler.github.io/threebody/#lineup). Swap the heavy body. Use **Compare** twice to see two different first lineups from almost the same triangle.

| What must hold through the first lineup for every starting triangle with $BC>AC>AB$? | Exactly when |
|---|---|
| BC stays strictly longest and the first lineup is collision-free | $m_B\ge m_A$ |
| AB stays strictly shortest, possibly shrinking to zero | $m_B\ge m_C$ |
| All three sides keep their ranks and stay positive | $m_B\ge\max(m_A,m_C)$ |

If A is heavier than B, the same masses and ranking allow A in the middle, B in the middle or a binary collision. BC can even lose the lead and regain it. If you know only the **shape**, a right or obtuse triangle keeps its longest side for every positive mass choice. For every acute scalene triangle, some masses can change the lead before lineup.

**A collision within an interval of width $10^{-11}$.** Put masses $(4,1,1)$ at $(0.5,0)$, $(-0.5,0)$ and $(x,1.2)$. Exactly one offset in this bracket produces an A–B collision at first lineup,

$$
\boxed{0.03354879058 < x < 0.03354879059.}
$$

**A test for close-encounter solvers.** Miss this offset by $\delta$ inside the bracket. At first lineup the separation $AB$ is between $0.0456\delta^2$ and $0.0464\delta^2$ on the left, and between $0.0297\delta^2$ and $0.0302\delta^2$ on the right. The [interval proof](docs/lineup-certificate.md) bounds the whole bracket. A [stronger check](docs/lineup-shortcut.md) extends uniqueness to a window two million times wider. After that check, a two-constant formula predicts the gap to within 0.1% for offsets at least $10^{-17}$ from the reported center in that window.

[Mass proof](docs/side-order.md) · [Angle proof and two reversals](docs/shape-order.md) · [Interval proof](docs/lineup-certificate.md) · [Numerical experiment](docs/lineup-lab.md)

**Scope.** These predictions require release from rest with no outside forces. They determine a feature of the motion without finding the full trajectory. The tests hold for attractive pair potentials proportional to $-r^{-\alpha}$ for [all $0<\alpha\le2$](docs/side-order.md#at-the-inverse-square-potential). For $\alpha>2$ every ranking admits a binary first event for any fixed masses. With [four or more equal masses](docs/side-order.md#four-or-more-bodies), even the longest or shortest edge can change arbitrarily soon before the simplex flattens.

## Research manuscripts

| Read the draft | What it establishes |
|---|---|
| [First syzygy](docs/first-syzygy.pdf) | Exact tests for the first lineup, the strong-force boundary and a unique offset inside a certified interval. |
| [Steering a cloud](docs/steering.pdf) | The cutoff at dimension five, initial speed limits and checks for quantum simulations. |
| [Turning plane](docs/precession.pdf) | The slowest precession for given masses, angular momentum and shortest and longest sides. |

These AI-assisted drafts await independent review. See [prior work](docs/three-body-history.md) and [progress on issue #3](docs/research-status.md).

## How to describe the full motion

Draw an arrow from C to A and one from C to B. Subtract them to get the third side. C can move. Keep both arrows, their velocities and the center of mass, and you can recover the complete classical state of three known masses in 3D.

[![Two arrows form a moving triangle. The gold line shows its plane turning in space.](docs/plane.webp)](https://hendler.github.io/threebody/)

Open [index.html](index.html) directly for the offline lab. Drag to orbit, toggle the triangle and its plane, or follow a body. Change the masses, positions and velocities under **Starting positions, velocities and masses**. You can download the trajectory as CSV.

## One energy, two kinds of motion

Let $u=A-C$ and $v=B-C$. With unit masses and $G=1$, the internal energy is

$$
\boxed{H=|p|^2+|q|^2+p\cdot q-\left(\frac{1}{|u|}+\frac{1}{|v|}+\frac{1}{|u-v|}\right).}
$$

Here $p,q$ are the momenta of A and B in the center-of-mass frame. C has momentum $-p-q$. Its motion produces the cross term. [Derive it for unequal masses](docs/triangle-wave.md#one-hamiltonian).

- **One orbit.** Hamilton's equations give velocities and forces. Exact starting data determine a trajectory up to a singularity. Chaos can amplify small errors.
- **One wave.** Replace $p,q$ with $-i\hbar\nabla_u,-i\hbar\nabla_v$ in $i\hbar\partial_t\psi=H\psi$. The wave evolves deterministically. A position measurement samples its probability density. The six coordinates belong to two arrows in ordinary 3D.

The lab uses distinguishable particles, Newtonian attraction or ideal springs, and nonrelativistic quantum mechanics. It quantizes the motion of matter. The gravitational field remains a prescribed pair interaction.

## One push that wins at every margin

For a cloud of three unit masses, how likely can we make C end up closer to A? Start with the round Gaussian wave in the [experiment](docs/focus.md). Allow one quadratic phase and choose when to measure. With equal springs or free flight, the best push has a simple formula in units with $\hbar=1$,

$$
\Phi_*=\frac{k}{2\sqrt3}(BC^2-AC^2),\qquad
P_{\max}=\frac12+\frac{\arctan k+k/(1+k^2)}{\pi}.
$$

The added energy is $3k^2/2$. When it equals the initial kinetic energy, $k=1$ and the best chance is **90.9155%**. The same push and time maximize **every threshold** of the normalized side difference $x=\sqrt3(BC^2-AC^2)/(BC^2+AC^2+AB^2)$. [Move the finish line](https://hendler.github.io/threebody/#response) and select **Show the quantum optimum**. The proof covers all 21 phase coefficients and a classical cloud with matching momentum spread.

The [dimension cutoff](docs/focus.md#the-change-at-dimension-five) is sharp. One push wins at all margins for every budget in dimensions one through four. Starting at five, another push can beat it at high margins. The ordinary closer-body question still has the same optimum in every dimension.

With Newtonian attraction, we derive the [first-order change in the optimal push](docs/weak-gravity.md) for weak coupling on a fixed finite time interval. At unit strength, numerical evaluation favors a slight inward squeeze and an earlier measurement. The full optimum at finite coupling remains open. For $k=25$ and unit coupling, the same phase gives **over 99.35%** at $t=1/\sqrt{626}$. This [lower bound](docs/focus-gravity.md) uses a short flight and a large energy budget. It gives no useful lower estimate at $k=1$.

## How fast can a push change the odds?

Start with a cloud of triangles. Draw each shape as a point on a disk. The center is equilateral, the rim is a lineup, and the right half means **C is nearer A**. The [shape calculation](docs/shape-response.md) uses two scaled combinations of the same arrows, $X=(A-B)/\sqrt2$ and $Y=(2C-A-B)/\sqrt6$. Write $z=(X,Y)$.

A quadratic phase $\Phi=z^\top S z/2$ has 21 independent coefficients. It adds velocity $Sz$ classically, or multiplies the wave by $e^{i\Phi}$ when $\hbar=1$. For a cloud with uniformly random orientation, **two numbers determine its entire initial change in shape probabilities**. The [proof](docs/shape-response.md) gives the two numbers, the cheapest push producing them and the extension to more bodies.

For a round starting cloud in all six coordinates with no current, set $k^2=\mathbb E|Sz|^2/\mathbb E|z|^2$. For the probability $P$ of any fixed set of shapes, the sharp bound and the push that attains it for AC shorter than BC are

$$
|P'(0)|\le \frac{4k}{\pi},
\qquad
\Phi_*=\frac{k}{2\sqrt3}(BC^2-AC^2).
$$

Pull A toward C, push B away from C and let C recoil. This is an instantaneous limit for the stated family of pushes. The later evolution depends on the force and on the state.

**One triangle has an even simpler rule.** Let $x$ run horizontally from $-1$ to $1$ on the shape disk. The optimal push adds $\Delta\dot x=2k(1-x^2)$ to its rightward speed at that instant, whatever its size or incoming velocity. Pick a point on the [shape map](https://hendler.github.io/threebody/#quantum) and choose **Try in 3D** to launch that shape under gravity.

[**Aim the push**](https://hendler.github.io/threebody/#response) in the exact spring example. Change its direction. Match the momentum spreads to make the classical and quantum shape distributions coincide. Then try the same push on one triangle under gravity.

## Can identical starting pictures give different futures?

[![The quantum wave moves probability between opposite halves of the triangle shape disk over one cycle.](docs/wave.webp)](https://hendler.github.io/threebody/#quantum)

[**Jump to the first peak**](https://hendler.github.io/threebody/#quantum) in the gravitational wave experiment and switch from **+i** to **−i**. Two specific waves start with the same probability density everywhere. Their different relative phases make the probabilities of AC shorter than BC separate by **over 27 percentage points** near $t=2.538$.

$$
P_\pm(t)\approx\tfrac12\pm0.1364\sin(0.619t).
$$

For these [two preparations](examples/triangle-wave.json), the error is below **0.5 percentage points** over $0\le t\le10.2$. A 50/50 mixture gives equal chances at every time. [Read the derivation and error argument](docs/triangle-wave.md) or [check the arithmetic](formal/WaveCheck.lean).

**Research status.** [Link et al.](https://arxiv.org/pdf/2611.41774#page=20) proved equal-mass ordering and asked about unequal masses. [Plato machine](https://www.alphaxiv.org/abs/2612.first-syzygies-common-force-law) gave counterexamples for unequal masses. Our results classify guarantees for each fixed ranking. The classical and quantum proofs are research drafts pending independent review. [The literature comparison](docs/three-body-history.md) explains what the search could establish and where priority remains open.

## Reproduce and verify

The main Python scripts run on 3.11+ with the standard library. Install Node.js to include the JavaScript integrations in the tests. The [two-arrow solver](scripts/triangle.py) integrates the two sides with velocity Verlet. Tests compare it to an independent [Cartesian solver](scripts/forced_motion.py) and the [browser implementation](web/triangle.js). The fixed-step solvers stop before close encounters they detect as too fast to resolve. Numerical error can still accumulate.

```sh
python3 -B scripts/first_lineup.py
python3 -B scripts/detector_lab.py
python3 -B scripts/detector_period.py
python3 -B scripts/curve_lab.py
python3 -B scripts/spin_step.py
python3 -B scripts/gap_benchmark.py
python3 -B scripts/lineup_shortcut.py --verify
python3 -B scripts/certify_lineup.py
python3 -B scripts/focus.py --strength 1 --margin 0.5
python3 -B scripts/shape_response.py --push 1 0 --time 0.5
python3 -B scripts/triangle_wave.py
python3 -B scripts/design_wave.py --check
python3 -B scripts/triangle.py --case tilt --steps 4320
python3 -B scripts/triangle.py --case pass --csv > orbit.csv
python3 -B -m unittest discover -s scripts -p 'test_pair*.py'
python3 -B scripts/focus_dimensions.py
python3 -B scripts/focus_perturbation.py
just proof
just paper
just manuscripts
```

- `just demo` rebuilds the standalone HTML from [web/](web/). `just paper` rechecks the collision bracket and regenerates the figures and all six one-page PDFs with pdfLaTeX, Latin Modern and TikZ. `just manuscripts` rebuilds the three longer PDFs in `docs/`.
- `just proof` runs Lean 4.37.1 on one thread without Mathlib. The [formal scope](formal/README.md) lists the algebraic statements and their assumptions. Calculus, physical interpretation and numerical integration are separate.
- An optional [independent quadrature check](scripts/check_wave_quadrature.py) uses NumPy. The lab and the rational checks need no scientific Python packages.
- Browser tests use Playwright. Run `python3 -B scripts/check_demo.py` with optional `--browser webkit` or `--browser firefox`. Add `--orbit-preview docs/plane.webp --wave-preview docs/wave.webp` to regenerate both animations with FFmpeg.
- After committing the generated files, `just publish` publishes only the HTML, the nine PDFs and an empty `.nojekyll` to `origin/gh-pages`. GitHub Pages serves that branch from its root.

## Related experiments

The [observation tests](docs/observational-tests.md) compare earlier solar-system models with measurements. They are separate from the mathematical results above.

<details>
<summary>Weighing the bodies, the turning plane and what distances can hide</summary>

## Can three frames reveal the masses?

[Try an accelerating camera](https://hendler.github.io/threebody/#weigh). In the tumbling example the first three position samples give mass and velocity estimates that predict **538 later frames**. With a stationary camera the largest body position error is **0.000291** model units. With an accelerating camera it grows to **2.02**, while the largest side-length error stays at **0.000163**.

This experiment uses synthetic positions without measurement noise. Run `python3 -B scripts/weigh_triangle.py` or give it an orbit CSV downloaded from the lab. The [derivation](docs/weighing.md) explains the ambiguous shapes and gives a sharp bound for exact geometry and bounded acceleration errors.

## How fast must the plane turn?

Choose **Down the axis** in the 3D view. The gold line is the intersection of the triangle's plane with a fixed plane perpendicular to angular momentum. [One-page argument](moving-plane.pdf).

Let $D$ be the longest side right now and $J$ the magnitude of angular momentum about the center of mass. In a nonplanar orbit with positive masses, the gold line turns at least

$$
\frac{4J}{MD^2}\quad\text{radians per time unit.}
$$

The factor **4** is sharp. For fixed masses, replace $M/4$ in the denominator by $\max_i m_i(M-m_i)/M$. The [proof](docs/turning-plane.md) also gives the speed at a straight crossing and a deadline for a half-turn if a bound on the group's size holds.

With both extreme lengths fixed, the [sharp minimum](docs/precession.pdf) occurs for an isosceles triangle with a heaviest mass opposite the shortest side. For equal masses and shortest side $d$, the lower bound improves to $9J/[2M(D^2-d^2/4)]$.

In the default orbit, the line sweeps **582.6°** in nine time units. Integrating the minimum speed over that same run gives about **224.4°**. These are numerical measurements. The inequality follows independently from the geometry.

**Research status.** Relative coordinates and the direction of precession are established results. See [Drory](https://arxiv.org/abs/2410.14737) and [Hsiang and Straume, equation 54](https://arxiv.org/pdf/math-ph/0608060#page=17). This note develops a direct proof, the sharp diameter bounds and the crossing formula. Priority for these refinements remains unverified.

## If you can only measure distances

The [spin experiment](https://hendler.github.io/threebody/#spin) studies observations, including prescribed wind, drag and thermal lift. Two motions can have the same distances even if the underlying equations are deterministic. Under specified force and sensor bounds, a radial push and four angle readings can recover the missing direction. See the [experiment guide](docs/spin-lab.md), [earlier paper](docs/archive/four-readings.pdf) and [fixed-clock proof](docs/camera.md). Run `just spin-paper` to regenerate that paper.

For known point masses under gravity, exact labelled squared distances, first derivatives and second derivatives leave [at most two possible distance histories](docs/pair-motion.md). “One bit” means a single yes-or-no answer can settle which history applies. Other experiments cover [100-body reconstruction](docs/pulse-physics.md#reconstruction-from-squared-distances), [measurement time](docs/observation-time.md), [hidden spin](docs/masking.md) and [forecast accuracy under uncertain forces](docs/forecast.md).

</details>

[Four bodies](docs/tetrahedron.md) can hide their different futures through six derivatives. In the [wind experiment](docs/masking.md), one smooth shared acceleration field can hide the spin for the same leading cost as independent inputs. A spatial slope cap can raise the cost.

## Rust simulator and equation discovery

See the [archive and model changes](archive/README.md). The [Rust simulator](archive/threebody-core/README.md) models three bodies with gravity and optional approximate electromagnetic forces. The [CLI](archive/threebody-cli/README.md) writes trajectories and metadata. The discovery crate fits sparse equations to simulated accelerations and checks predictions by forward simulation. The external fields above live in the Python and browser experiments.

```sh
mkdir -p results/manual
cargo run -p threebody-cli -- example-config --out results/manual/config.json
cargo run -p threebody-cli -- example-ic --preset three-body --out results/manual/ic.json
cargo run -p threebody-cli -- simulate --config results/manual/config.json \
  --ic results/manual/ic.json --output results/manual/traj.csv --steps 200 --dt 0.01
cargo run -p threebody-cli -- discover --input results/manual/traj.csv \
  --sidecar results/manual/traj.json --out results/manual/top_equations.json
```

Run `cargo test` for the Rust suite. The [previous guide](archive/README_OLD.md) covers optional LLM workflows, numerical benchmarks and field models. The [archived exploratory paper](docs/archive/academic_paper.pdf) and its [source](docs/archive/academic_paper.tex) are preserved with an [evidence check](docs/paper-check.md) explaining why its reported prediction gains need stronger controls.
