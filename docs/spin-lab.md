# Three bodies, four angle readings

[**One-page paper**](archive/four-readings.pdf) · [**Download the offline simulation**](https://github.com/Hendler/threebody/raw/refs/heads/research/pair-motion/index.html) · [Full proof](four-readings.md) · [Lean verification](../formal/README.md)

Two triangles can spin in opposite directions while all three side lengths agree. How do you tell which way one is turning?

**Push B away from A. Measure angle BAC twice before the middle of the push and twice after.** With bounded measurement error and a limit on how fast the remaining angular acceleration changes, those four readings can match the best worst-case accuracy of a continuous angle recording.

![Two gravity simulations rotate in opposite directions. At time zero B receives a radial velocity change. The angle at A opens in one trial and closes in the other.](spin.webp)

## Run the experiment

Open the [spin experiment](https://hendler.github.io/threebody/#spin) or [`index.html`](../index.html#spin) from your checkout. In the downloaded HTML choose **Spin experiment**. The animation, physics, plots and CSV export work offline in one file. No server or build is required. The header links to the new 3D motion paper. This experiment has its [own one-page paper](archive/four-readings.pdf), rebuilt with `just spin-paper`.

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

The target $\omega$ is the angular speed of the ray from A to B **toward the ray from A to C**, evaluated at the center of the push. Both rays can be moving. [The proof](four-readings.md) gives the estimator, longer-pulse timing and the matching examples. The lower bound applies to unknown forces satisfying the residual limit. A known force law, additional sensors or a statistical noise model may give more information. [The physics note](pulse-physics.md) derives the demo's limits and explains how to use measured distances.

**If only the sign is missing**, a guaranteed answer exists exactly when the known magnitude exceeds $Mc/k$. For possible spins $+1$ and $-1$ and the default impulse, an angle error cap of 5 microradians suffices. At 5.5 microradians even a continuous recording can be ambiguous. [Lean checks the strict threshold](../formal/Direction.lean).

**What if a camera misses the optimal times?** In the [110-frame clock experiment](camera.md), only eleven frames fall in the observation window. With a unit impulse, $M=108$, possible spins $\pm1$ and error up to one microradian, **exactly six frames are required** for a guaranteed sign decision. Every five-frame choice admits an indistinguishable pair. The six frames at indices $-3,-2,-1,1,2,3$ always suffice. [Lean checks the integer examples and the counting argument](../formal/Camera.lean).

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
