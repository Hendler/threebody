# How many bodies does a lunar forecast need?

[Try both stations](https://hendler.github.io/threebody/#planets) · [One-page note](../lunar-forecast.pdf) · [Rotate the January gaps](https://hendler.github.io/threebody/#moon) · [All 1,094 readings](../examples/lunar-ranges.csv) · [Calculation](../scripts/planet_check.py) · [Tests](../scripts/test_pair_planets.py)

**The Sun gets us most of the way.** In a 30-day January 2025 replay, the predicted position of the Moon relative to Earth differed from JPL Horizons by 19,815 km with Earth and Moon, and by 902 m with the Sun added. Adding the other planets alone increased that last gap to 1,049 m. With the leading corrections for shape and relativity, the gap fell to about 6 cm.

That's a test of propagation from given starting states. To check how well the orbits match observations, we used 2024 laser round trips from **two telescopes** and repeated the experiment starting from **two different published orbits**.

## What did the telescopes see?

Median absolute differences between predicted and observed one-way equivalent ranges, in **metres**, with monthly restarts. Each row uses the starting positions, velocities and gravitational parameters from the named source. The last column uses that source's published Moon state at each launch.

| Station | Source | Sun, Earth, Moon | Ten point masses | Ten bodies with corrections, 45 pairs | Simplified, 24 pairs | Published orbit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Grasse | JPL DE440 | 70.852 | 60.769 | 0.445 | **0.445** | 0.443 |
| Apache Point | JPL DE440 | 90.167 | 89.587 | 0.476 | **0.476** | 0.477 |
| Grasse | INPOP21a | 70.822 | 60.690 | 0.419 | **0.418** | 0.422 |
| Apache Point | INPOP21a | 90.225 | 89.671 | 0.535 | **0.535** | 0.541 |

**The close scores have a limited meaning.** Each laser observation measures a single range. The orbits share an approximate model of light travel, the telescope, lunar reflector and Earth's motion during the pulse. Those common errors can be larger than the differences between the orbits. INPOP21a and DE440 differ in 3D by a median of about 2.4 m at these epochs, yet produce similar range scores. The last digits allow comparison of this calculation and do not establish millimetre accuracy. There is no evidence here of outperforming JPL.

**A stronger comparison than two similar medians.** At every one of the 1,094 launch times, with either source and monthly starts, replacing the published Moon state with the simplified forecast changed the predicted range by **less than 27 mm** and the geocentric 3D position by **less than 10 cm**. These are maxima on this sample. Switching from 45 to 24 pairs changed each predicted range by less than 1 mm. These paired comparisons avoid confusing the telescope model's errors with orbital differences.

For any two predicted ranges $a,b$ and any shared measurement $y$,

$$
\big|\,|a-y|-|b-y|\,\big|\le |a-b|.
$$

So the 27 mm limit also bounds the change in each absolute miss, even if the same measured range is corrected later. Changing the predictions themselves would require rechecking the limit. [Lean checks the inequality and sharpness](../formal/Range.lean). A separate [integer calculation](../formal/Grasse.lean) checks both sets of predictions against the stored range pairs. The CSV preserves six decimals in metres for numerical comparisons.

### What if we only start on January 1?

| Station | Source | Three bodies | 24 pairs | Published orbit | Largest 3D gap to source |
| --- | --- | ---: | ---: | ---: | ---: |
| Grasse | JPL DE440 | 224.028 m | 0.466 m | 0.443 m | 3.54 m |
| Apache Point | JPL DE440 | 92.952 m | 0.440 m | 0.477 m | 1.59 m |
| Grasse | INPOP21a | 223.986 m | 0.438 m | 0.422 m | 3.54 m |
| Apache Point | INPOP21a | 92.974 m | 0.503 m | 0.541 m | 1.59 m |

The largest difference in range between 24 and 45 pairs grew to 0.157 m when rounded up. A smaller median range miss at one station can coexist with a larger 3D error. The observations at Apache Point end in August, and those at Grasse in December.

### Which changes matter?

On the Grasse data with monthly DE440 starts, adding the seven other planets reduced the median miss from 70.85 to 60.77 m. Including Earth's equatorial bulge took it to 13.25 m. First-order relativistic corrections took it to 2.34 m. Including the Moon's rotating quadrupole took it to 0.445 m. These effects depend on order and geometry. Model errors can cancel.

In a separate January 2025 test, adding **one planet at a time** changed the predicted Earth-to-Moon vector after 30 days as follows. Each planet or planetary system is represented by one mass at its barycenter.

| Added to Sun, Earth and Moon | 3D shift from the three-body prediction | 3D gap to JPL Horizons |
| --- | ---: | ---: |
| None | 0 | 901.68 m |
| Mercury | 1.62 m | 900.22 m |
| Venus | 135.57 m | 1,023.02 m |
| Mars | 21.00 m | 883.24 m |
| Jupiter | 63.06 m | 938.70 m |
| Saturn | 7.73 m | 908.52 m |
| Uranus | 0.19 m | 901.84 m |
| Neptune | 0.08 m | 901.75 m |

Each shift is a vector length, so the numbers cannot simply be added. For a distant mass the **difference** in its pulls on Earth and Moon scales roughly as mass divided by distance cubed, times their separation. Venus can matter more than Jupiter when it is close. This ordering belongs to one particular month.

## Why 24 pairs?

For each body $i$ use a moving arrow $r_i=x_i-x_E$ from Earth. Its acceleration is $a_i-a_E$. The Earth-to-Moon arrow gets the following contribution from any other mass $j$,

$$
\mu_j\left(\frac{r_j-r_M}{|r_j-r_M|^3}-\frac{r_j}{|r_j|^3}\right).
$$

The solver also tracks Earth's barycentric motion. No body is nailed down. Each retained Newtonian pair acts on both members. With three core bodies and $k$ added planets, the full model has $(3+k)(2+k)/2$ pairs. Our simplified model keeps $3+3k$. It omits only the Newtonian links between added planets and restricts detailed corrections to the core. This interaction pattern is established, for example in [REBOUND's type 1 test particles](https://rebound.hanno-rein.de/ipython_examples/Testparticles/).

**An advance bound.** In Newtonian point gravity alone, the 21 missing links initially change the added planets' accelerations. Those planets move before the effect reaches the core. The first possible change in the Moon's relative position is proportional to the fourth power of time. For each of the 24 monthly starts, the [first-day proof](omission.md) bounds the effect of removing those links by less than **4 µm** throughout the first day. This bound excludes shape, relativity and numerical error. The monthly and yearly results above are experiments.

## Does this work for other systems?

[Io and Europa](jupiter.md) provide a counterexample to blindly keeping only the pairs that touch three chosen bodies. That would let Jupiter accelerate toward the Sun while two of its moons miss that pull. A shared acceleration restores much of the lost accuracy. The [one-page proof](../shared-gravity.pdf) gives a sharp rule for sharing a single point source's pull.

## Reproduce it

Only the two optional source scripts need a network connection and SpiceyPy. The public page and Python summary use [frozen scores](../examples/lunar-comparison.json). The computations use [archived states](../examples/lunar-states.json) and [Grasse geometry](../examples/grasse-geometry.json).

~~~sh
python3 -B scripts/planet_check.py --show
python3 -B scripts/omission.py
python3 -B scripts/planet_check.py
python3 -B scripts/planet_check.py --all
python3 -B scripts/planet_check.py --steps-per-day 384
python3 -B scripts/planet_check.py --timing
just proof
~~~

The integration uses Node.js and Python 3.11+ with no third-party packages. The default checks the 24-pair predictions against the CSV. `--all` also integrates all stages and checks the table. To regenerate, run `python3 -B scripts/planet_check.py --write` followed by `just paper`. A source check needs SpiceyPy 8.5.0. Run `python3 -B scripts/grasse_source.py` followed by `python3 -B scripts/planet_source.py`. They check hashes, cache about 85 MB in `results/ranging` and use another 22 MB temporarily. Both take `--write` to rebuild inputs.

### Inputs and controls

* [POLAC's 1969–2024 archive](https://polac.obspm.fr/llrdatae.html) supplies all normal points in 2024 at Grasse (01910, 963 readings on 67 dates) and Apache Point (70610, 131 on 23 dates). A normal point combines many laser returns. Nearby readings share timing and model errors. We checked Apache Point after choosing the force model on Grasse. No constants were fitted to these returns. Data credit goes to both stations and the Paris Observatory Lunar Analysis Centre.
* The [laser method](laser.md) converts each predicted round trip to equivalent one-way range. The same approximate timing model, pressure correction, JPL reflector coordinates, surface orientations, Earth velocity and solar position at launch are used in all rows. For Apache Point we fix the station at $(-1463999.073,-5166632.621,3435012.802)$ m, using the [published APOL coordinates](https://chinarxiv.org/items/chinaxiv-202503.00091). Station motion, detailed weather and tides are among the omissions. These are our range calculations. Neither JPL nor the French team supplied the reported residuals.
* The [JPL DE440](https://ssd.jpl.nasa.gov/doc/Park.2021.AJ.DE440.pdf) and [French INPOP21a](https://www.imcce.fr/content/medias/recherche/equipes/asd/inpop/inpop21a.pdf) solutions predate the 2024 readings. We use [DE440s](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/) and [INPOP21a TDB](https://ftp.imcce.fr/pub/ephem/planets/inpop21a/), geometric positions and velocities in J2000 axes at 00:00 TDB on each start date. Each integration uses one solution's own starting states and GM values, including the French archive's Earth–Moon total minus lunar GM for Earth. The shape coefficients and the common measurement calculation stay fixed. The INPOP comparison changes the dynamical input, while sharing the observation model.
* The [January 2025 replay](moon.md) starts the original three bodies from Horizons DE441. The seven extra starting states come from DE440s. A separate check against [Horizons](https://ssd.jpl.nasa.gov/horizons/) DE441 gave initial planet positions within 1 mm. Planetary system barycenters include each planet's satellites. The Sun is body 10, Earth 399, the Moon 301 and the other systems 1, 2, 4, 5, 6, 7 and 8.
* The [propagator](../scripts/solar_system.js) receives initial states, gravitational parameters, starting date, requested elapsed times and force choices. It cannot see the laser durations or later ephemeris states. The [scoring script](../scripts/planet_check.py) reads those separately. Endpoints are the same even if intermediate readings are omitted. The [regressions](../scripts/test_pair_planets.py) cover both sources, all 1,094 times, the range calculation, a separate three-body integrator, frame rotations and a sharp five-body example.

### Which physics?

Newtonian accelerations use pairwise forces, including the reaction of Earth. For each extended body's gravity field we add the gradient of the following potential per unit test mass,

$$
\frac{\mu R^2}{|r|^5}\left[\frac{J_2}{2}(|r|^2-3z^2)+3C_{22}(x^2-y^2)\right].
$$

Here $x,y,z$ are components along that body's axes. Earth uses only $J_2$. The Moon uses both terms. The [DE440 header](https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de440/header.440) gives the reference radii and coefficients. The [IAU angle series in NAIF's PCK](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc) supplies approximate orientation, including precession of the mean Earth pole and the Moon's changing orientation. We do not integrate spin or a deforming interior.

For relativity we use [Park et al., equation 27](https://ssd.jpl.nasa.gov/doc/Park.2021.AJ.DE440.pdf#page=5) with both PPN parameters equal to one, using Newtonian accelerations inside first-order terms. The 45-pair calculation includes every pair for the point-mass corrections. The 24-pair version restricts the explicit relativistic sums and shape corrections to the Sun, Earth and Moon, while retaining all planets in the potentials and Newtonian accelerations of those three. The measured 45-to-24 change includes **both** simplifications. Only the [first-day bound](omission.md) isolates dropping the Newtonian links.

The integration uses classical fourth-order Runge–Kutta with 192 steps per day, allowing velocity-dependent accelerations. A fractional step reads off-grid epochs without altering the grid. Doubling the resolution changed the predicted ranges by less than 0.3 mm across the two starting rules. In the January replay, the last 24-pair gap to JPL was 6.258, 6.248 and 6.246 cm at 192, 384 and 768 steps per day. These are numerical consistency checks.

### Cost and scope

A 30-day forecast at this resolution needs 23,040 evaluations of acceleration. In the two ten-body versions each evaluation computes 24 or 45 Newtonian pairs, and 6 or 90 directed relativistic terms. On one Apple silicon Mac with Node 26.15.1 the median over five warmed runs was 15 ms for three Newtonian bodies, 93 ms for 24 pairs and 221 ms for 45 pairs. These are local timings, sensitive to load. They exclude startup, observation geometry and fitting.

JPL builds a much more detailed solar-system solution with hundreds of asteroids, Kuiper belt objects, tidal and rotational dynamics and decades of measurements. We did not benchmark production of that solution. Using its [precomputed interpolation coefficients](https://ssd.jpl.nasa.gov/planets/eph_export.html) is fast. Thirty local DE440s lookups using SpiceyPy took about 0.22 ms after loading. The value of the simplified calculation is that it lets us change the physics and see what changes in the forecast.
