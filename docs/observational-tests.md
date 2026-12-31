# Earlier observation tests

[Back to the two-arrow model](../README.md) · [Open these comparisons](https://hendler.github.io/threebody/#applications)

## How close can a small model get to the Moon?

[Try one planet at a time in 3D](https://hendler.github.io/threebody/#moon). After 30 days in January 2025 the predicted Earth-to-Moon position differed from JPL Horizons by **19,815 km** with two bodies and **902 m** with the Sun. Adding seven more point masses made it **1,049 m**. Adding Earth's bulge, relativity and the Moon's rotating, uneven gravity brought it to **6.3 cm** with 24 pairs. That measures agreement with a [published orbit](moon.md) from a shared start.

### Compare predictions with real measurements

[Replay a laser pulse](https://hendler.github.io/threebody/#laser). At Grasse in 2024, JPL DE440 came closer than the three-body model on **952 of 963** readings with monthly restarts. The median absolute range miss fell from **2,722 km** with Earth and Moon to **70.85 m** with the Sun. The [uncertainty slider](laser.md) shows how many comparisons survive a chosen allowance for errors.

[Switch between two telescopes and two published orbits](https://hendler.github.io/threebody/#planets). We restarted each month with the named source's positions, velocities and gravity constants. These are median absolute errors in **metres** against the same 2024 laser data for each station.

| Station | Readings | Source | Ten point masses | With corrections, 24 pairs | Published orbit |
|---|---:|---|---:|---:|---:|
| Grasse | 963 | JPL DE440 | 60.769 | **0.445** | 0.443 |
| Apache Point | 131 | JPL DE440 | 89.587 | **0.476** | 0.477 |
| Grasse | 963 | INPOP21a | 60.690 | **0.418** | 0.422 |
| Apache Point | 131 | INPOP21a | 89.671 | **0.535** | 0.541 |

**Why 24 pairs?** Keep the triangle and connect each of seven planets to its three corners. All ten bodies move. Going from 45 pairs to 24 and keeping the detailed corrections within the trio changed every monthly range prediction by **less than 1 mm**. For pure Newtonian gravity the [first-day proof](omission.md) bounds the effect of skipping those 21 interactions on the Earth-to-Moon vector by **less than 4 µm** at all 24 starts.

**What the scores mean.** The 24-pair forecast stayed within **27 mm in range** and **10 cm in 3D** of the source at all 1,094 observation times with monthly restarts. Starting just once in January grew the largest 3D gap to **3.54 m**. A laser measures one direction. Shared errors in our approximate telescope and timing model can hide orbit differences. Similar scores here cannot establish equal accuracy.

See the [one-page lunar note](../lunar-forecast.pdf), [data and methods](planets.md) and [Lean checks](../formal/README.md). Run `python3 -B scripts/planet_check.py --show` to inspect the table, `python3 -B scripts/planet_check.py --all` to recompute the comparisons with Node.js, and `python3 -B scripts/omission.py` for the first-day bound.

## Can two moons share one pull?

[Replay Io and Europa crossing](https://hendler.github.io/threebody/#jupiter). There are 15 pairs between Jupiter, its four largest moons and the Sun. Keeping only the 12 that touch Jupiter, Io or Europa leaves Ganymede and Callisto behind as Jupiter falls toward the Sun. Giving both moons a shared solar acceleration fixes most of the resulting error in the sky.

| Model | Median miss against 100 measured sky offsets | Largest change from all 15 pairs |
|---|---:|---:|
| Drop three pairs | 84.91 mas | 610.26 mas |
| Share one solar pull | **51.47 mas** | **2.62 mas** |
| All 15 pairs | 51.31 mas | — |
| JPL JUP365 | 51.80 mas | 3.00 mas |
| Lainey V2.0 | 49.66 mas | 27.57 mas |

One mas is a milliarcsecond. These [PHEMU15 observations](jupiter.md) come from light curves on 39 dates. The computed orbits start from JPL states each month.

**The rule.** Draw a ball around a group. Let $r<1$ be its radius divided by the distance from its center to a point source. Divide the source's pull at the center by $1+r^2$. This is the unique constant acceleration with the smallest worst relative error over the ball. That error is $2r/(1+r^2)$.

**Why it works.** For any multiple of the central pull, the worst relative error occurs at the nearest or farthest point. [Pólya's 1950 rule](https://doi.org/10.2307/2305170) for a positive interval then picks the harmonic mean of those two pulls. The [historical review](shared-gravity-history.md) explains the classical result and the geometric step. We present the gravity formula as a corollary.

The [one-page proof](../shared-gravity.pdf) and [Lean formalization](../formal/Shared.lean) concern a single source at an instant. At Jupiter's widest start, scaling the pull reduced the worst error from 0.4771% to 0.4765%. Both versions scored 51.47 mas. The big improvement came from keeping the Sun's pull. The proof gives no bound on orbital drift. Run `python3 -B scripts/jupiter_check.py` to reproduce the forecasts.
