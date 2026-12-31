# Three bodies, one moving plane

[**Run the 3D simulation**](https://hendler.github.io/threebody/) · [Predict the Moon](https://hendler.github.io/threebody/#laser) · [Weigh the bodies](https://hendler.github.io/threebody/#weigh) · [One-page paper](academic_paper.pdf) · [Full proof](docs/turning-plane.md) · [Lean](formal/README.md)

Three points make a triangle. Two arrows give you the whole triangle. Keep the arrows, how fast they change, and the motion of the center of mass. With the three masses, that's enough to follow every body in 3D.

[![A simulated triangle tumbles in 3D. Its plane cuts a fixed reference plane along the turning gold line.](docs/plane.webp)](https://hendler.github.io/threebody/)

## Try it

Open the [live page](https://hendler.github.io/threebody/) or open [`index.html`](index.html) locally. It runs offline. No server, build, account or external script is needed.

1. Drag to look around. Toggle **Triangle**, **Plane** and **Past triangles** separately. At a straight lineup, the three positions alone no longer pick out a unique plane.
2. Choose **Down the axis**. The gold line marks where the triangle's plane cuts the fixed plane perpendicular to total angular momentum. In a genuinely 3D orbit, it only turns counterclockwise from this view.
3. Follow A, B or C. The paths look different, but the three lengths stay the same. Changing the camera leaves the prediction untouched.
4. Try **Straight through** to see a lineup. Then try **Figure eight**. That orbit stays in one plane, so there is no unique gold line.
5. Open **Starting positions, velocities and masses** to run your own system and download a CSV. The arrow keys orbit the camera and + or − zoom when the scene has focus.

## The entire model

Let $e_A=C-B$, $e_B=A-C$ and $e_C=-e_A-e_B$. These are directed sides in ordinary space. Write $f_i=e_i/|e_i|^3$ and $M=m_A+m_B+m_C$. The same equation works for every side,

$$
\ddot e_i=G\big[m_i(f_A+f_B+f_C)-M f_i\big].
$$

This follows by subtracting the Newtonian accelerations of two bodies. The center of mass $R$ coasts in a straight line. Recover A by adding $(m_Ce_B-m_Be_C)/M$ to $R$, then follow the sides to B and C. The same formula recovers their velocities.

Newton's equations determine the motion from exact initial data between collisions. Chaos can amplify small errors. Brownian motion introduces random increments. The 3D experiment uses deterministic gravity alone, with no privileged body or extra spatial dimension.

## Which orbit matches the laser measurements?

[Replay a measured round trip](https://hendler.github.io/threebody/#laser). JPL DE440 matched the lunar laser data from Grasse more closely than our three-body model on **952 of 963** readings from 2024. The median absolute range miss was **2,722 km** with Earth and Moon alone, **70.8 m** with the Sun included and **0.44 m** with JPL DE440.

Those scores use JPL starting positions and velocities each month. Choose **Start once on Jan 1** to see the three-body median miss grow to **224 m**. JPL comes closer on **960 of 963** readings in that comparison.

Laser timing measures range along one line of sight. Our approximate light-time calculation and surface geometry contribute to all three errors. [Check the measurements and limitations](docs/laser.md) or run `python3 -B scripts/laser_check.py` offline. Add `--one-start` for the January start.

**Could those errors change the result?** Try the uncertainty slider. Even if each reported miss were off by 10 m, JPL would still come closer on at least **539 readings** with monthly starts. The [Lean proof](formal/Range.lean) checks why a gap larger than twice the allowance survives. The 10 m is a hypothetical test.

[Play January 2025 in 3D](https://hendler.github.io/threebody/#moon) to isolate the effect of the Sun. After 30 days the predicted Moon position relative to Earth differs from JPL Horizons by **19,815 km** with two bodies and **0.90 km** with three. This [separate experiment](docs/moon.md) measures agreement with JPL, using no laser data. Run `python3 -B scripts/lunar_check.py` to reproduce it.

## Can three frames reveal the masses?

[Try an accelerating camera](https://hendler.github.io/threebody/#weigh). In the tumbling example the first three position samples give mass and velocity estimates that predict **538 later frames**. With a stationary camera the largest body position error is **0.000291** model units. With an accelerating camera it grows to **2.02**, while the largest side-length error stays at **0.000163**.

This experiment uses synthetic positions without measurement noise. Run `python3 -B scripts/weigh_triangle.py` or give it an orbit CSV downloaded from the lab. The [derivation](docs/weighing.md) explains the ambiguous shapes and gives a sharp bound for exact geometry and bounded acceleration errors.

## A speed limit you can test

Let $D$ be the longest side right now and $J$ the magnitude of angular momentum about the center of mass. In a nonplanar orbit with positive masses, the gold line turns at least

$$
\frac{4J}{MD^2}\quad\text{radians per time unit.}
$$

The factor **4** is sharp. For fixed masses, replace $M/4$ in the denominator by $\max_i m_i(M-m_i)/M$. The [proof](docs/turning-plane.md) also gives the speed at a straight crossing and a deadline for a half-turn if a bound on the group's size holds.

In the default orbit, the line sweeps **582.6°** in nine time units. Integrating the minimum speed over that same run gives about **224.4°**. These are numerical measurements. The inequality follows independently from the geometry.

**Research status.** Relative coordinates and the direction of precession are established results. See [Drory](https://arxiv.org/abs/2410.14737) and [Hsiang and Straume, equation 54](https://arxiv.org/pdf/math-ph/0608060#page=17). This note develops a direct proof, the sharp diameter bounds and the crossing formula. Priority for these refinements remains unverified.

## Reproduce and verify

Python 3.11+ uses the standard library. The [two-arrow solver](scripts/triangle.py) integrates the two sides with velocity Verlet. Tests compare it to an independent [Cartesian solver](scripts/forced_motion.py) and the [browser implementation](web/triangle.js). The fixed-step solvers stop before close encounters they detect as too fast to resolve. Numerical error can still accumulate.

```sh
python3 -B scripts/triangle.py --case tilt --steps 4320
python3 -B scripts/triangle.py --case pass --csv > orbit.csv
python3 -B -m unittest discover -s scripts -p 'test_pair*.py'
just proof
just paper
```

- `just demo` rebuilds the standalone HTML from [web/](web/). `just paper` also regenerates the graph and the [one-page PDF](academic_paper.pdf) with pdfLaTeX, Latin Modern and TikZ.
- `just proof` runs Lean 4.37.1 on one thread without Mathlib. The [formal scope](formal/README.md) lists the algebraic statements and their assumptions. Calculus, physical interpretation and numerical integration are separate.
- Browser tests use Playwright. Run `python3 -B scripts/check_demo.py` with optional `--browser webkit` or `--browser firefox`. Add `--orbit-preview docs/plane.webp` to regenerate the animation with FFmpeg.
- After committing the generated files, `just publish` publishes only the HTML, PDF and an empty `.nojekyll` to `origin/gh-pages`. GitHub Pages serves that branch from its root.

## If you can only measure distances

The [spin experiment](https://hendler.github.io/threebody/#spin) studies observations, including prescribed wind, drag and thermal lift. Two motions can have the same distances even if the underlying equations are deterministic. Under specified force and sensor bounds, a radial push and four angle readings can recover the missing direction. See the [experiment guide](docs/spin-lab.md), [earlier paper](docs/archive/four-readings.pdf) and [fixed-clock proof](docs/camera.md). Run `just spin-paper` to regenerate that paper.

For known point masses under gravity, exact labelled squared distances, first derivatives and second derivatives leave [at most two possible distance histories](docs/pair-motion.md). “One bit” means a single yes-or-no answer can settle which history applies. Other experiments cover [100-body reconstruction](docs/pulse-physics.md#reconstruction-from-squared-distances), [measurement time](docs/observation-time.md), [hidden spin](docs/masking.md) and [forecast accuracy under uncertain forces](docs/forecast.md).

## Rust simulator and equation discovery

The [Rust simulator](threebody-core/README.md) models three bodies with gravity and optional approximate electromagnetic forces. The [CLI](threebody-cli/README.md) writes trajectories and metadata. The discovery crate fits sparse equations to simulated accelerations and checks predictions by forward simulation. The external fields above live in the Python and browser experiments.

```sh
mkdir -p results/manual
cargo run -p threebody-cli -- example-config --out results/manual/config.json
cargo run -p threebody-cli -- example-ic --preset three-body --out results/manual/ic.json
cargo run -p threebody-cli -- simulate --config results/manual/config.json \
  --ic results/manual/ic.json --output results/manual/traj.csv --steps 200 --dt 0.01
cargo run -p threebody-cli -- discover --input results/manual/traj.csv \
  --sidecar results/manual/traj.json --out results/manual/top_equations.json
```

Run `cargo test` for the Rust suite. The [previous guide](README_OLD.md) covers optional LLM workflows, numerical benchmarks and field models. The [archived exploratory paper](docs/archive/academic_paper.pdf) and its [source](docs/archive/academic_paper.tex) are preserved with an [evidence check](docs/paper-check.md) explaining why its reported prediction gains need stronger controls.
