# One pull for many moons

[Play the crossings](https://hendler.github.io/threebody/#jupiter) · [One-page proof](../shared-gravity.pdf) · [Lean](../formal/Shared.lean) · [Sky measurements](../examples/jupiter.json) · [Predictions](../examples/jupiter-scores.json)

**Let the whole group fall toward the Sun.** In the [lunar experiment](planets.md) we could skip the interactions between seven additional planets with little effect on short predictions. Try that near Jupiter and an important detail changes. If Jupiter, Io and Europa all accelerate toward the Sun, dropping the Sun's pull on Ganymede and Callisto changes their orbits relative to Jupiter.

Restoring **one common acceleration** for those two moons reduced the largest discrepancy from the full six-body sky prediction from **610.26 to 2.62 milliarcseconds**. This is a result on the 100 sampled observations. The separate proof below says which constant vector is safest when only the group's size and center are known.

## The observation test

An occultation happens when one moon passes in front of another as seen from Earth. Their changing brightness can tell us the apparent offset of their centers on the sky. Each observation gives **two** coordinates across the sky.

We used every normal-quality, two-coordinate occultation of Io by Europa or Europa by Io in the [PHEMU15 catalogue](https://nsdb.imcce.fr/obsphe/obsphe-en/Jmu/phemu15-astrom.html), version 2017.01.27. The [column definitions](https://nsdb.imcce.fr/obsphe/obsphe-en/Jmu/phemu15-explan2_e.htm) specify first type, quality flag 0, codes 1o2 and 2o1. This gives **100 observations on 39 UTC dates at 49 observatories** from 12 December 2014 to 26 June 2015. Several observatories can see the same crossing. We selected the rows before running any of the orbits. Credit goes to the observers and [Saquet et al. (2018)](https://doi.org/10.1093/mnras/stx2957).

Each miss is the length of the difference between a predicted and measured two-dimensional offset in **milliarcseconds** (mas). One mas is 1/3,600,000 of a degree. The second column of numbers takes the median on each date and then the median of those 39 numbers. The last column compares predicted offsets with the 15-pair model, regardless of what the telescopes saw.

| Model | Median miss | Median by date | 95th percentile miss | Largest gap to 15 pairs |
|---|---:|---:|---:|---:|
| Jupiter, Io, Europa as point masses | 6,075.13 | 5,326.18 | 16,745.13 | 19,909.84 |
| Add Jupiter's shape | 365.01 | 368.77 | 963.88 | 1,968.46 |
| Also add Ganymede and Callisto | 52.45 | 53.34 | 134.08 | 20.23 |
| Add the Sun, all 15 pairs | 51.31 | 56.34 | 130.59 | — |
| Use only the 12 pairs touching the original three | 84.91 | 76.15 | 299.66 | 610.26 |
| 12 pairs and copy Jupiter's solar acceleration | 51.47 | 56.33 | 130.60 | 2.62 |
| **12 pairs and share the optimal constant** | **51.47** | **56.33** | **130.60** | **2.62** |
| 14 pairs, skip only Ganymede–Callisto | 51.47 | 56.29 | 130.60 | 2.78 |
| JPL JUP365 via Horizons | 51.80 | 55.97 | 130.69 | 3.00 |
| Lainey V2.0 via the catalogue | 49.66 | 57.10 | 140.02 | 27.57 |

The shared approximation beat simply dropping the three pairs on **66 out of 100** observations. Its median separation from the JPL prediction was 1.02 mas. The two shared alternatives were within **0.003 mas** of each other at the stored resolution. Using the center's unscaled acceleration is already very effective here. The 14-pair result shows what happens when both solar interactions are evaluated directly and just the mutual attraction between the two outer moons is omitted.

**Try observation 83.** The page opens at the largest discrepancy between dropping three pairs and keeping all 15. From Murrumbateman, Australia, on March 29, 2015, Europa appeared in front of Io. The catalogue offset was 159.4 mas west and 469.9 mas south. Dropping three pairs put Europa on the wrong side east to west. Sharing the solar pull put it west of Io again. The miss fell from 508.02 to 119.18 mas. This is an illustration chosen for the large change. The table includes the entire selected sample.

The catalogue estimates offsets from light curves with the help of a model. Each offset is a reduced observation. The two published orbits and the measurements need not be independent. Our integrations use JPL monthly starts, and the JPL comparison uses the same viewing geometry. No constants were fitted to these readings. The small differences between the best median scores do not show that one orbit is more accurate.

## Which single acceleration is best?

Take the field $g$ of one Newtonian point source, a center at distance $D$ and all points in a ball of radius $R<D$ about that center. Let $r=R/D$. Among **all constant vectors** $w$, the unique choice minimizing the largest relative error over the ball is

$$
w_*=\frac{g_0}{1+r^2},
\qquad
\max_{\rm ball}\frac{\|w_*-g\|}{\|g\|}=\frac{2r}{1+r^2},
$$

where $g_0$ is the field at the center. For example, a radius one quarter of the distance gives a multiplier $16/17$ and a worst relative error $8/17$. For a target error $\epsilon$ between zero and one, use the rule only if

$$
r \le \frac{\epsilon}{1+\sqrt{1-\epsilon^2}}.
$$

If the group is wider, one can split it or calculate individual accelerations. This is a test for a **single source**. Several large accelerations can nearly cancel. Even a small relative error in each can matter for their difference.

### Proof

Choose distance units with $D=1$ and acceleration units with $\|g_0\|=1$. Choose axes so the source is at zero and the center is $e_1=(1,0,0)$. Reverse both vectors so the true field points outwards. Write $x$ for a point in the ball, $t=\|x\|>0$, $u=\|x-e_1\|\le r$, and $b=1+r^2$. The field is $x/t^3$. For any constant $w$, write $v=bw$. Its squared relative error multiplied by $b^2$ is

$$
S(x,v) = \left\|b\frac{x}{t}-t^2v\right\|^2
       = b^2+t^4\|v\|^2-2bt\,x\cdot v.
$$

**Lower bound from two points.** Put $p=1-r$ and $q=1+r$. The weighted average of the two endpoint errors satisfies

$$
\frac{q^2 S(pe_1,v)+p^2 S(qe_1,v)}{p^2+q^2}
=4r^2+(1-r^2)^2\|v-e_1\|^2.
$$

At least one error is at least this average. Only $v=e_1$ can attain a maximum as low as $4r^2$.

**Upper bound everywhere.** Take $v=e_1$. Substitute $2x\cdot e_1=1+t^2-u^2$. Factoring the difference gives

$$
4r^2-S(x,e_1)=
\left[r^2-(t-1)^2\right]\left[t^2+(1-r^2)(t+1)\right]+bt(r^2-u^2).
$$

Since $|t-1|\le u\le r<1$, both terms are nonnegative. The two endpoints give equality. Divide by $b^2$ and take square roots to recover the stated optimum and the unique sharing rule.

[Lean](../formal/Shared.lean) proves the normalized score identity, the two bounds, the minimax equivalence and uniqueness over a linearly ordered field. The normalization and interpretation as the physical force are given here. No orbit, fitting or probability assumption enters the proof.

Grouping forces and approximating smooth fields across a region have a substantial history. See [Dehnen (2014)](https://doi.org/10.1186/s40668-014-0001-7) for fast multipole methods in gravity. Our question is specifically about a single constant vector and **relative** error over a ball. Priority for this exact formulation is unverified.

## What we calculated

* **Seven starts.** At 00:00 TDB on the first of each month, take geometric positions and velocities of the moons relative to Jupiter from [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) in ICRF axes (JUP365). Use the Sun relative to the Jupiter system barycenter from DE440s and subtract Jupiter's offset. Use JPL [satellite and planet GMs](https://ssd.jpl.nasa.gov/sats/phys_par/sep.html) and [solar GM](https://ssd.jpl.nasa.gov/astro_par.html). Only starts, times, masses and force choices go to the [integrator](../scripts/solar_system.js).
* **Moving origin.** The same arrow equations as in the [Moon calculation](planets.md) evolve each position relative to Jupiter by subtracting Jupiter's acceleration. Every exact pair acts in both directions. We include Jupiter's leading even gravity harmonics with $R_J=71{,}492$ km, $J_2=0.014696572$ and $J_4=-0.000586609$ from the [Juno gravity solution](https://doi.org/10.1038/nature25776). We use the polynomial part of the [IAU pole](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc). The extra acceleration is the gradient of $-\mu_J \sum_{n=2,4} J_n (R_J/d)^n P_n(z/d)/d$ at distance $d$, with $z$ measured along the pole and $P_n$ the Legendre polynomial. Higher harmonics, pole oscillations, tides, relativistic effects and other planets are omitted.
* **Sharing the pull.** On each force evaluation use $D$ from Jupiter to the Sun and $R$ equal to the larger of the Jupiter-to-Ganymede and Jupiter-to-Callisto distances. Reuse the Sun's already computed point-mass pull on Jupiter, scaled by $D^2/(D^2+R^2)$ for both moons. Apply the opposite forces to the Sun. This preserves linear momentum at the force level. The shared force need not point along the exact pair separation, so the rule can introduce a torque. It uses 12 distinct Newtonian pair distances plus the shared calculation. No runtime speedup is claimed. The largest $r$ at the seven starts was 0.002383, giving an instantaneous bound below 0.477%. No bound on later accumulated position error follows.
* **From orbits to the sky.** Convert reception times from UTC to TDB and rotate the catalogue stations from ITRF93 using the [Earth orientation and ephemeris files](../scripts/grasse_source.py). Use WGS84 geodetic coordinates. Solve for the Jupiter barycenter's light time, then apply Jupiter's offset at that emission time. All our scores and the JPL score share this sightline and velocity. Iterate the remaining few seconds of light time for each moon separately with local velocity and the leading central acceleration. Compute the foreground moon's right ascension minus the background moon's, multiplied by the cosine of mean declination, and the declination difference. We use geometric directions corrected for light travel, without a detailed aberration, refraction or light-bending model. The Lainey offsets are reconstructed separately from the catalogue's observed-minus-computed columns.
* **Numerics and replay.** Classical RK4 takes 384 steps per day plus temporary steps to read observations between grid points. At 768 steps per day every predicted offset at the 100 observation times changed by less than 0.004 mas. The four-minute animation interpolates quadratically between sky predictions two minutes before, at and two minutes after each observation. Endpoint geometry uses the moving station and an extrapolation of Jupiter's small offset from its barycenter. The ring at the measured instant uses the catalogue position. The disks use mean radii at the common Jupiter distance, with illustrative textures. No light curve is synthesized.

## Reproduction

~~~sh
python3 -B scripts/jupiter_check.py --show
python3 -B scripts/jupiter_check.py
python3 -B scripts/jupiter_check.py --steps-per-day 768
just proof
just paper
~~~

The first command only reads the saved table. Recomputing forecasts needs Python 3.11+ and Node.js. The [tests](../scripts/test_pair_jupiter.py) check selection, projection, the force gradient, action and reaction, and the replay. Use `--write` on the scoring script to regenerate the saved data.

For optional source verification, run `python3 -B scripts/jupiter_source.py` with SpiceyPy 8.5.0 and network access. It reuses the local NASA files from the lunar test, or downloads about 45 MB of kernels the first time. It verifies fixed source hashes and the Horizons frame, solution and epochs. The small Horizons requests run sequentially. Add `--write` only to replace the [input data](../examples/jupiter.json).
