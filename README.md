# Three bodies, one moving plane

[**Run the 3D simulation**](https://hendler.github.io/threebody/) · [Predict the Moon](https://hendler.github.io/threebody/#planets) · [Jupiter's moons](https://hendler.github.io/threebody/#jupiter) · [Weigh the bodies](https://hendler.github.io/threebody/#weigh)

**One-page papers** · [The moving plane](academic_paper.pdf) · [Lunar forecasts](lunar-forecast.pdf) · [One pull for many moons](shared-gravity.pdf) · [Lean proofs](formal/README.md)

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

## How close can a small model get to the Moon?

[Try one planet at a time in 3D](https://hendler.github.io/threebody/#moon). After 30 days in January 2025 the predicted Earth-to-Moon position differed from JPL Horizons by **19,815 km** with two bodies and **902 m** with the Sun. Adding seven more point masses made it **1,049 m**. Adding Earth's bulge, relativity and the Moon's rotating, uneven gravity brought it to **6.3 cm** with 24 pairs. That measures agreement with a [published orbit](docs/moon.md) from a shared start.

### Compare predictions with real measurements

[Replay a laser pulse](https://hendler.github.io/threebody/#laser). At Grasse in 2024, JPL DE440 came closer than the three-body model on **952 of 963** readings with monthly restarts. The median absolute range miss fell from **2,722 km** with Earth and Moon to **70.85 m** with the Sun. The [uncertainty slider](docs/laser.md) shows how many comparisons survive a chosen allowance for errors.

[Switch between two telescopes and two published orbits](https://hendler.github.io/threebody/#planets). We restarted each month with the named source's positions, velocities and gravity constants. These are median absolute errors in **metres** against the same 2024 laser data for each station.

| Station | Readings | Source | Ten point masses | With corrections, 24 pairs | Published orbit |
|---|---:|---|---:|---:|---:|
| Grasse | 963 | JPL DE440 | 60.769 | **0.445** | 0.443 |
| Apache Point | 131 | JPL DE440 | 89.587 | **0.476** | 0.477 |
| Grasse | 963 | INPOP21a | 60.690 | **0.418** | 0.422 |
| Apache Point | 131 | INPOP21a | 89.671 | **0.535** | 0.541 |

**Why 24 pairs?** Keep the triangle and connect each of seven planets to its three corners. All ten bodies move. Going from 45 pairs to 24 and keeping the detailed corrections within the trio changed every monthly range prediction by **less than 1 mm**. For pure Newtonian gravity the [first-day proof](docs/omission.md) bounds the effect of skipping those 21 interactions on the Earth-to-Moon vector by **less than 4 µm** at all 24 starts.

**What the scores mean.** The 24-pair forecast stayed within **27 mm in range** and **10 cm in 3D** of the source at all 1,094 observation times with monthly restarts. Starting just once in January grew the largest 3D gap to **3.54 m**. A laser measures one direction. Shared errors in our approximate telescope and timing model can hide orbit differences. Similar scores here cannot establish equal accuracy.

See the [one-page lunar note](lunar-forecast.pdf), [data and methods](docs/planets.md) and [Lean checks](formal/README.md). Run `python3 -B scripts/planet_check.py --show` to inspect the table, `python3 -B scripts/planet_check.py --all` to recompute the comparisons with Node.js, and `python3 -B scripts/omission.py` for the first-day bound.

## Can two moons share one pull?

[Replay Io and Europa crossing](https://hendler.github.io/threebody/#jupiter). There are 15 pairs between Jupiter, its four largest moons and the Sun. Keeping only the 12 that touch Jupiter, Io or Europa leaves Ganymede and Callisto behind as Jupiter falls toward the Sun. Giving both moons a shared solar acceleration fixes most of the resulting error in the sky.

| Model | Median miss against 100 measured sky offsets | Largest change from all 15 pairs |
|---|---:|---:|
| Drop three pairs | 84.91 mas | 610.26 mas |
| Share one solar pull | **51.47 mas** | **2.62 mas** |
| All 15 pairs | 51.31 mas | — |
| JPL JUP365 | 51.80 mas | 3.00 mas |
| Lainey V2.0 | 49.66 mas | 27.57 mas |

One mas is a milliarcsecond. These [PHEMU15 observations](docs/jupiter.md) come from light curves on 39 dates. The computed orbits start from JPL states each month.

**The rule.** Draw a ball around a group. Let $r<1$ be its radius divided by the distance from its center to a point source. Divide the source's pull at the center by $1+r^2$. This is the unique constant acceleration with the smallest worst relative error over the ball. That error is $2r/(1+r^2)$.

**Why it works.** For any multiple of the central pull, the worst relative error occurs at the nearest or farthest point. [Pólya's 1950 rule](https://doi.org/10.2307/2305170) for a positive interval then picks the harmonic mean of those two pulls. The [historical review](docs/shared-gravity-history.md) explains the classical result and the geometric step. We present the gravity formula as a corollary.

The [one-page proof](shared-gravity.pdf) and [Lean formalization](formal/Shared.lean) concern a single source at an instant. At Jupiter's widest start, scaling the pull reduced the worst error from 0.4771% to 0.4765%. Both versions scored 51.47 mas. The big improvement came from keeping the Sun's pull. The proof gives no bound on orbital drift. Run `python3 -B scripts/jupiter_check.py` to reproduce the forecasts.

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

The Python scripts run on 3.11+ with the standard library. Install Node.js to include the JavaScript integrations in the tests. The [two-arrow solver](scripts/triangle.py) integrates the two sides with velocity Verlet. Tests compare it to an independent [Cartesian solver](scripts/forced_motion.py) and the [browser implementation](web/triangle.js). The fixed-step solvers stop before close encounters they detect as too fast to resolve. Numerical error can still accumulate.

```sh
python3 -B scripts/triangle.py --case tilt --steps 4320
python3 -B scripts/triangle.py --case pass --csv > orbit.csv
python3 -B -m unittest discover -s scripts -p 'test_pair*.py'
just proof
just paper
```

- `just demo` rebuilds the standalone HTML from [web/](web/). `just paper` also regenerates the figures and all three one-page PDFs with pdfLaTeX, Latin Modern and TikZ.
- `just proof` runs Lean 4.37.1 on one thread without Mathlib. The [formal scope](formal/README.md) lists the algebraic statements and their assumptions. Calculus, physical interpretation and numerical integration are separate.
- Browser tests use Playwright. Run `python3 -B scripts/check_demo.py` with optional `--browser webkit` or `--browser firefox`. Add `--orbit-preview docs/plane.webp` to regenerate the animation with FFmpeg.
- After committing the generated files, `just publish` publishes only the HTML, the three PDFs and an empty `.nojekyll` to `origin/gh-pages`. GitHub Pages serves that branch from its root.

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
