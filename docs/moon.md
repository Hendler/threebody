# Where will the Moon be after 30 days?

[Rotate the orbits](https://hendler.github.io/threebody/#moon) · [Inputs and reference](../examples/horizons-2025.json) · [Python comparison](../scripts/lunar_check.py) · [Tests](../scripts/test_pair_moon.py)

**What is the reference?** This replay measures 3D agreement with JPL Horizons. To check our forecasts and JPL against measured round-trip times, see the [Grasse laser comparison](laser.md). A laser range constrains only one direction.

**Which planets matter?** The [extended replay](planets.md) measures the shift from adding each planet separately and compares both JPL and INPOP21a with two observatories. In the live view, choose a planet and drag the magnified **Gap to JPL**. Each dot shows the 3D difference on one day. The ring radius adapts to each model.

The Earth can sit still **on the screen** while the Sun pulls on it. In a frame following Earth, the Moon's acceleration includes the difference between the Sun's pulls on the Moon and Earth. Ignoring the Sun loses that difference.

Start with the same Earth and Moon position and velocity on January 1, 2025. Predict forward without correcting the trajectories. Measure the three-dimensional separation between our Moon-from-Earth vector and the corresponding [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) vector. A miss along the orbit counts even if the Earth–Moon distance happens to agree.

| Elapsed days | Earth and Moon only | Including the Sun |
|---:|---:|---:|
| 1 | 115.17 km | 0.004 km |
| 7 | 3,622.97 km | 0.166 km |
| 14 | 19,433.26 km | 0.637 km |
| 30 | 19,815.36 km | 0.902 km |
| Root mean square over all 30 days | 15,603.11 km | 0.676 km |

This compares two isolated point-mass calculations with a detailed ephemeris. Horizons is itself a model informed by observations. The sample is one retrospective month with a known initial state. The error figures exclude measurement uncertainty and make no prediction about another month. Other bodies, extended mass distributions and relativistic terms are absent from the toy system. The comparison tests the effect of including solar gravity. A correct Cartesian integration of the same three bodies gives the same answer.

## Reproduce the experiment

Run the following from the repository root. The first two commands are offline. The third rechecks the data against the public NASA/JPL API with three sequential requests.

~~~sh
python3 -B scripts/lunar_check.py
python3 -B scripts/lunar_check.py --steps-per-day 192
python3 -B scripts/lunar_check.py --verify-source
~~~

The only inputs to the predictor are the initial nine coordinates, nine velocity components, and the three gravitational parameters. The later positions are passed to a separate scoring function. The two-body comparison receives the same relative position and velocity of the Moon and the same gravitational parameters of the Earth and Moon. No parameter is fitted to later positions.

## Which data?

- [JPL Horizons API](https://ssd-api.jpl.nasa.gov/doc/horizons.html), source DE441, geometric vectors in ICRF axes, solar system barycenter as origin. The labels are Sun 10, Earth 399 and Moon 301. Units are km and km/s. Epochs are January 1 through January 31 inclusive at 00:00 TDB each day. Light-time corrections are off.
- [JPL's published gravitational parameters](https://ssd.jpl.nasa.gov/astro_par.html), in the same order, are $132712440041.279419$, $398600.435507$ and $4902.800118$ km³/s². These numbers include $G$. The table gives the solar value in m³/s², which we divide by $10^9$.
- The fixture contains the initial states and 30 subsequent differences of position. The verifier in [lunar_check.py](../scripts/lunar_check.py) reconstructs these values from the original queries. The app does not contact JPL.

## Which equation?

Take $r$ from Earth to Moon and $s$ from Earth to Sun. Write $\mu_i=Gm_i$ and $F(x)=x/|x|^3$. Subtract Earth's acceleration from the Moon's to obtain

$$
\ddot r=-(\mu_E+\mu_M)F(r)+\mu_S\,[F(s-r)-F(s)].
$$

The two-body calculation retains only the first term. The second calculation evolves **both** moving arrows using the [triangle rule](turning-plane.md). Observing from Earth is a change of coordinates. Treating Earth as unaccelerated would change the physics.

## Numerical check

Both forecasts use 96 steps of 900 seconds per day. Each step applies velocity Verlet three times with fractions $c,1-2c,c$, $c=1/(2-\sqrt[3]2)$, a [fourth-order composition](https://doi.org/10.1016/0375-9601(90)90092-3). The middle fraction is negative. The browser computes both paths in JavaScript and scores the last completed day while playing. The markers show reference dates, and body icons are enlarged. A map at this scale cannot resolve a one-kilometer difference by eye.

Doubling the step count changed the predicted vectors by less than 0.2 m at all 30 checkpoints. An independent Runge–Kutta integration in Cartesian coordinates agreed within 0.2 m at the final checkpoint. These comparisons check numerical consistency. They do not prove a 0.2 m bound on the physical forecast.
