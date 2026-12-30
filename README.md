# Three bodies · How far can we predict?

[**Read the one-page paper**](academic_paper.pdf) · [Mathematical proof](docs/masking.md) · [Lean verification](formal/README.md) · [Earlier paper audit](docs/paper-check.md)

Put three bodies at the corners of a triangle. Spin it clockwise in one trial and counterclockwise in another. Can you tell which way it started from the lengths of the three sides?

With gravity alone, the lengths in our example eventually give the answer. **With small unknown forces, even perfect continuous measurements can give identical readings in both trials.** We calculate how much extra acceleration that takes, construct the two motions and check them by simulation.

## Try a forecast in wind

Use Python 3.11 or later. The examples use the standard library, one CPU thread and no GPU, training or network access.

```sh
python3 -B scripts/forecast.py
python3 -B scripts/forecast.py --horizon 0.05
```

Suppose we know every starting position and velocity. The [example file](examples/windy.json) adds wind, wind shear, drag, a temperature gradient with a simple lift response, and a constant acceleration on each body. An extra unknown acceleration of up to 0.2 per body represents what we might have missed. We want the distance between bodies 0 and 1 to within **0.001** in the example's units.

| Time ahead | Nominal distance | Best possible worst-case error, approximately | Is the tolerance achievable? |
|---:|---:|---:|---|
| 0.10 | 3.979815 | 0.001939 to 0.002003 | No predictor can guarantee it |
| 0.05 | 3.989953 | 0.000492 to 0.000500 | Yes, for the exact nominal solution |

No amount of computing fixes the first row if those unknown accelerations really are possible. A shorter forecast works. Measuring the environment well enough to reduce the uncertainty to 0.05 also works at the original horizon.

```sh
python3 -B scripts/forecast.py --ic examples/windy.json --unknown-accel 0.05 --tolerance 0.001
```

These are short-time bounds on the model, excluding numerical error. Inputs can vary independently by body. In pure gravity a uniform extra acceleration shared by all bodies cancels out of their distances. The temperature field is prescribed and the response needs calibration. See [the equations, input format and proof](docs/forecast.md) before applying this to real data.

## What does “one bit” mean?

Under Newtonian gravity in a vacuum, suppose we know the masses and measure each labelled pair's squared distance, its rate of change and its second derivative exactly. For **any number of bodies in 3D**, at most two different distance histories fit while motion stays regular. If two fit, one yes-or-no answer chooses between them. In the triangle that answer is the direction of spin. The bit describes what is still missing **after** all the measurements.

Newton's equations are deterministic away from singularities. Sensitivity to small errors can make a deterministic motion hard to predict. Brownian motion is a stochastic model with random increments. The experiments here require neither chaos nor a probability model. See [determinism, noise and the proof](docs/pair-motion.md).

## How long can an unknown force hide the answer?

```sh
python3 -B scripts/mask_spin.py
```

For a unit triangle with masses 1, 4 and 1, the first difference in squared distances is proportional to $t^5$. The smallest per-body acceleration budget that could hide the spin over a short interval of length $T$ is

$$
C(T)=\sqrt3\,T^3+O(T^4).
$$

**Cut the acceleration uncertainty eightfold and the longest ambiguous time roughly halves** in the small-input limit. The script calculates inputs that hide all three side lengths at once. The last column shows the residual gap after applying them. The normalized acceleration approaches one as the interval shrinks.

The [general argument](docs/masking.md) turns the leading cost for a noncollinear triangle or a configuration spanning 3D into a finite optimization at the initial positions. [Lean checks](formal/README.md) the two-candidate algebra, the derivative table, the triangle's optimal leading coefficient and the scalar forecast inequalities. The continuous-time estimates and numerical solver are outside those formal proofs.

**Research status.** There is [prior work on the generic two-solution count](https://arxiv.org/pdf/1606.04387#page=14) and on [observability with unknown inputs](https://arxiv.org/abs/2201.07610). The sharp acceleration cost is the proposed contribution. Priority is unverified. The next physical question is how the cost changes when a single spatial wind field constrains the forces on all bodies.

## More experiments

| Command | What to check |
|---|---|
| `python3 -B scripts/pair_motion.py` | Reconstruct two motions from nine exact readings in a [1, 2, 1 triangle](docs/pair-motion.md) |
| `python3 -B scripts/many_body.py 4` | See the same ambiguity with a fourth body out of the plane |
| `python3 -B scripts/range_snapshot.py` | Recover a missing edge from [four moving reference points](docs/range-snapshot.md). For 100 bodies this takes 390 measured links instead of 4,950 |
| `python3 -B scripts/observation_time.py` | Test how [sensor error](docs/observation-time.md) delays identification under gravity alone |

## Verify and regenerate

```sh
python3 -B -m unittest discover -s scripts -p 'test_pair*.py'
just proof
just paper
```

`just proof` uses [Lean 4.37.1](formal/lean-toolchain) with one compiler thread. `just paper` runs both experiments and uses pdfLaTeX, Latin Modern and TikZ to regenerate [academic_paper.pdf](academic_paper.pdf) from [its source](academic_paper.tex). It checks that the result is one page. Intermediate files stay under `results/`.

## Rust simulator and equation discovery

The [Rust simulator](threebody-core/README.md) models three bodies with gravity and optional approximate electromagnetic forces. The [CLI](threebody-cli/README.md) writes trajectories and metadata. The discovery crate fits sparse equations to simulated accelerations and checks predictions by forward simulation. The external fields above live in the Python experiments.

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
