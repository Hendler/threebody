# Three bodies, four angle readings

[**One-page paper**](academic_paper.pdf) · [**Download the offline simulation**](https://github.com/Hendler/threebody/raw/refs/heads/research/pair-motion/index.html) · [Full proof](docs/four-readings.md) · [Lean verification](formal/README.md)

Two triangles can spin in opposite directions while all three side lengths agree. How do you tell which way one is turning?

**Push B away from A. Measure angle BAC twice before the middle of the push and twice after.** With bounded measurement error and a limit on how fast the remaining angular acceleration changes, those four readings can match the best worst-case accuracy of a continuous angle recording.

![Two gravity simulations rotate in opposite directions. At time zero B receives a radial velocity change. The angle at A opens in one trial and closes in the other.](docs/spin.webp)

## Run the experiment

Open [`index.html`](index.html) in a browser from your checkout, or save the download above as `index.html` and open it locally. The animation, physics, plots and CSV export work offline in one file. No server or build is required. The paper link in the header opens the PDF beside the HTML in a checkout. The footer also links to the PDF on GitHub.

1. Select **No push** and replay. In a vacuum both angles stay at 60° while the triangles spin in opposite directions.
2. Restore the push. The default estimates are about $+0.990$ and $-0.990$ rad per time unit. Their uncertainty is at most $0.567$. Neither interval contains zero, so both signs are clear.
3. Change **Sampling** to 60 frames per time unit. The bound rises to $1.8108$ and no longer certifies the signs. At 240 it falls to $0.6228$. A fixed camera uses the best symmetric pair of frame offsets under this rule.
4. Choose **Wind + lift** and **Try matched pulses**. Switch between a flat and a triangular push. The readings change, while the four sample times and the bound stay fixed.
5. Under **A fixed camera clock**, pick any five of the eleven frames. The page finds two opposite spins that could give identical readings. Select **Use six decisive frames** to see where those motions separate.
6. In **A perfect sensor**, play both controlled orbits. A shared controller cancels gravity and adds forces that keep every side length identical in both runs. Even perfect ranges can miss the sign in this wider class.

## The result in one line

For a short push of strength $k$, with timing variance $\sigma^2$, angular error at most $\epsilon$ radians and a bound $M$ on the slope of the residual angular acceleration,

$$
h=(3\epsilon/M)^{1/3},\qquad c=\sqrt{3(h^2+\sigma^2)},\qquad
\text{read at } \pm(c-h),\ \pm(c+h),\qquad
|\widehat\omega-\omega|\le Mc/k.
$$

The pulse is centered at zero, fits between the inner readings and satisfies $3\sigma^2\le h^2$. Its **detailed shape drops out**. The guarantee is sharp for each even profile in this class. For an impulse, reducing sensor error by a factor of eight halves the uncertainty. For a longer flat push lasting $2\delta$, even a perfect continuous angle history can leave uncertainty $M\delta/k$.

The target $\omega$ is the angular speed of the ray from A to B **toward the ray from A to C**, evaluated at the center of the push. Both rays can be moving. [The proof](docs/four-readings.md) gives the estimator, longer-pulse timing and the matching examples. The lower bound applies to unknown forces satisfying the residual limit. A known force law, additional sensors or a statistical noise model may give more information. [The physics note](docs/pulse-physics.md) derives the demo's limits and explains how to use measured distances.

**If only the sign is missing**, a guaranteed answer exists exactly when the known magnitude exceeds $Mc/k$. For possible spins $+1$ and $-1$ and the default impulse, an angle error cap of 5 microradians suffices. At 5.5 microradians even a continuous recording can be ambiguous. [Lean checks the strict threshold](formal/Direction.lean).

**What if a camera misses the optimal times?** In the [110-frame clock experiment](docs/camera.md), only eleven frames fall in the observation window. With a unit impulse, $M=108$, possible spins $\pm1$ and error up to one microradian, **exactly six frames are required** for a guaranteed sign decision. Every five-frame choice admits an indistinguishable pair. The six frames at indices $-3,-2,-1,1,2,3$ always suffice. [Lean checks the integer examples and the counting argument](formal/Camera.lean).

**Research status.** Maneuvers for [angles-only navigation](https://doi.org/10.1109/TAES.2009.5259193) and [optimal differentiation with bounded noise](https://arxiv.org/abs/2111.12638) are established subjects. The proposed contribution is the four-reading result, the timing variance rule and the clock example with an exact sample count. Priority and real-world performance remain open.

## Reproduce the numbers

Use Python 3.11 or later. These calculations use the standard library and run locally on the CPU.

```sh
python3 -B scripts/spin_probe.py
python3 -B scripts/spin_probe.py --air --duration .003
python3 -B scripts/spin_probe.py --air --duration .004242640687119286 --profile tent
python3 -B scripts/spin_probe.py --air --duration .020
python3 -B scripts/camera_clock.py --frames -4 -3 -2 1 2
python3 -B scripts/perfect_spin.py
```

For your own short push, supply its full support width and timing variance about the centroid. This example assumes $k=1$, $M=144$ and $\epsilon=1$ microradian. Run it first to get the schedule, then append `--angles` followed by four readings in **radians**, in time order.

```sh
python3 -B scripts/spin_probe.py --duration .004243 --variance 7.5e-7 --jerk 144 --noise 1
```

The simulator uses equal point masses with Newtonian gravity. Wind mode adds shear, linear drag and lift from a prescribed temperature gradient. It models the mechanical effect of the field without solving fluid flow or heat transport. The settings are dimensionless. The guarantee assumes exact timing and actuation and excludes integration and rounding errors.

## Where the missing bit comes from

Newton's equations are deterministic while a regular solution exists. Chaos can amplify small initial errors. Brownian motion is a stochastic model with random increments. This experiment shows a third issue. Different motions can give the same observations even with no randomness.

For known point masses under gravity in 3D, suppose every labelled pair's squared distance, rate and second derivative are known exactly. [At most two distance histories](docs/pair-motion.md) fit for any number of bodies. **One bit** means one yes-or-no answer can settle the remaining choice after those measurements. In the triangle, that question can be the direction of spin. Unknown external forces change the problem.

| Run | Question |
|---|---|
| `python3 -B scripts/pair_motion.py` | Which two motions fit nine exact measurements? |
| `python3 -B scripts/many_body.py 4` | Can the ambiguity survive a fourth body outside the plane? |
| `python3 -B scripts/range_snapshot.py` | How can [four moving anchors](docs/range-snapshot.md) replace a full distance table? |
| `python3 -B scripts/anchor_probe.py 100` | Can [two pushes on four anchors](docs/pulse-physics.md#reconstruction-from-squared-distances) recover all 100 relative positions and velocities from 390 links and six exact curvature jumps? |
| `python3 -B scripts/observation_time.py` | How long does [passive identification](docs/observation-time.md) take under noise? |
| `python3 -B scripts/mask_spin.py` | [How much unknown acceleration](docs/masking.md) can hide a spin? See the [earlier one-page note](docs/archive/hiding-spin.pdf). |
| `python3 -B scripts/forecast.py` | What [forecast accuracy](docs/forecast.md) is possible in wind with an uncertain force? Try `--horizon 0.05`. |

## Verify and rebuild

```sh
python3 -B -m unittest discover -s scripts -p 'test_pair*.py'
just proof
just paper
```

The tests compare the independent Python and browser solvers when Node is available. `just proof` runs [Lean 4.37.1](formal/lean-toolchain) on one thread with the standard library. It checks the normalized minimax argument, the moment rule and other algebraic results. [Formal scope](formal/README.md) lists the calculus, physical assumptions and numerical work that remain outside Lean.

`just paper` regenerates [the offline lab](index.html), runs the table experiments and builds [the PDF](academic_paper.pdf) from [LaTeX](academic_paper.tex) with pdfLaTeX, Latin Modern and TikZ. It checks that the paper is one page. Use `just demo` to rebuild only the lab from [`web/`](web/) and the shared model parameters. Build products stay under `results/`.

Optional browser tests require Playwright and a local browser installation. The preview also requires FFmpeg with animated WebP support.

```sh
python3 -B scripts/check_demo.py
python3 -B scripts/check_demo.py --browser webkit
python3 -B scripts/check_demo.py --browser firefox
python3 -B scripts/check_demo.py --preview docs/spin.webp
```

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
