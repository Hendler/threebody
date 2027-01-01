# Which lunar orbit fits the measurements?

[Replay a laser pulse](https://hendler.github.io/threebody/#laser) · [Measurements and predictions](../examples/grasse-2024.csv) · [Calculate the ranges](../scripts/laser_check.py) · [Tests](../scripts/test_pair_laser.py)

**JPL DE440 came closest among these three orbits.** A telescope at Grasse, France, recorded how long light took to reach a reflector on the Moon and return. For each reading, we asked what the same clock would have recorded for three different orbits. We express the timing error as a distance by multiplying by the speed of light and dividing by two.

The [ten-body comparison](planets.md) adds the other seven planets, body shape, relativity, a second telescope and a second published orbit. For three bodies with monthly JPL starts, its separate integration gives a median of 70.852 m, within 5 mm of the 70.847 m calculated here.

## What the clock tells us

The table gives the median absolute miss and the root mean square (RMS) miss in **metres** across all 963 readings. Each reading has equal weight.

| Lunar orbit | Starting rule | Median | RMS | JPL closer than three bodies |
| --- | --- | ---: | ---: | ---: |
| Earth + Moon | Monthly | 2,722,040 | 5,553,300 | |
| Sun + Earth + Moon | Monthly | 70.85 | 122.69 | 952 / 963 |
| Sun + Earth + Moon | January 1 only | 224.00 | 291.30 | 960 / 963 |
| JPL DE440 | Published orbit at each launch | 0.44 | 0.59 | |

The Sun's pull on the Moon differs from its pull on Earth. Accounting for that difference improved **every** monthly prediction over Earth and Moon alone. Starting the two-body model just once put the reflector below the computed horizon on 25 readings. We leave those fields blank and withhold that model's full-year score. Both other orbits have a prediction for every reading.

The [Paris Observatory Lunar Analysis Centre (POLAC)](https://polac.obspm.fr/llrdatae.html) archive contains 963 Grasse **normal points** from 2024. Each combines many returns. They span 67 UTC dates from January 16 to December 21, with no April records. Nearby readings share sources of error. Grouping by observing date gives the same conclusion. DE440 has the smaller daily median absolute miss on **all 67 dates** for both starting rules.

**Try reading 929.** On December 18 at 21:28:25.1829792 UTC a pulse went to Apollo 15. Its recorded round trip of 2.5587002420808 seconds corresponds to 383,539,517.43 m. With a December 1 start, our three-body prediction was 184.09 m too long. The DE440 prediction was 1.52 m too long. Use **See an exception** to visit reading 321, where our absolute miss was about 11 cm and DE440's was 13 cm. A difference that small is hard to interpret with our approximate timing model.

## How much could the misses change?

Use the slider to try a **hypothetical** allowance of $b$ metres on each reported absolute miss. This is a sensitivity test. We have no measurement establishing a particular value of $b$.

Suppose our miss is $T$ and JPL's is $J$. The most favorable correction for our model reduces $T$ to $\max(0,T-b)$ while increasing $J$ to $J+b$. JPL stays closer under **every** permitted change exactly when

$$
T-J>2b.
$$

Equality allows a tie. When each miss can vary separately, we can make those worst changes on every reading at once. Counting the gaps above $2b$ therefore gives the **exact minimum** number of strict JPL wins. If the errors are linked, that count remains a lower bound.

| Allowance per miss | Monthly starts | January 1 only |
| --- | ---: | ---: |
| 0 m | 952 | 960 |
| 10 m | 539 | 824 |
| 35 m | 482 | 714 |
| 36 m | 481 | 708 |
| 111 m | 103 | 482 |
| 112 m | 86 | 480 |

It takes 482 wins to guarantee a majority. Losing that guarantee means the allowance permits a different outcome. It gives no evidence that the outcome actually reversed.

[Lean proves the rule](../formal/Range.lean) for arbitrary lists. A [separate executable check](../formal/Grasse.lean) reads the archived predictions rounded to millimetres and checks this table with integer arithmetic. Run `just proof` for both. The proof assumes the error bounds and leaves the physics, timing and quality of the data to the experiment.

## What we can claim

* A range tells us how far, along one line of sight. A sideways error can be nearly invisible. The [January 2025 animation](moon.md) instead compares full three-dimensional positions with JPL Horizons on a different set of dates.
* Our test measures the combined error of an orbit, a model of light travel and a measurement. The 44 cm figure describes **our calculation using DE440**. It cannot establish the accuracy limit of JPL's orbit or of the telescope.
* The 2024 measurements come after the laser data used to fit DE440, which run through 2020 in [Park et al. (2021), p. 9](https://ssd.jpl.nasa.gov/doc/Park.2021.AJ.DE440.pdf#page=9). These are processed observations from one station. The predictions share JPL initial states and auxiliary data, including orientations. This is a retrospective check of lunar dynamics.

## How we predict a reading

1. Select every record with year 2024 and station 01910 in the [POLAC archive](https://polac.obspm.fr/observations/TOTALOBS6924.DAT), before computing errors. The [MINI format](https://polac.obspm.fr/llrdatae2.html) gives UTC launch time, round-trip ticks of $10^{-13}$ seconds, reflector, pressure and wavelength. The five reflector codes in order from 0 to 4 are Apollo 11, Lunokhod 1, Apollo 14, Apollo 15 and Lunokhod 2.
2. Start both Newtonian orbits with geometric DE440 positions and velocities at 00:00 TDB on the first of each observed month, or only on January 1. Advance with the [fourth-order integrator](moon.md#numerical-check) at 96 steps per day. Read each launch from a fractional step without altering the trajectory. The DE440 comparison uses the published Moon relative to Earth directly at launch. Neither numerical orbit receives those later Moon states.
3. Change only the Moon's position and velocity relative to Earth. Use the same station, reflector orientation, Earth velocity, Sun position, surface pressure and clock calculation for each orbit. The [Grasse coordinates](https://ilrs.gsfc.nasa.gov/docs/2024/GMV-CPOD-SLR-0008_v1.0_Sentinel-3_and-6_SLR_Yearly_Report-2023.pdf#page=44) are fixed in the terrestrial frame. [Park et al., Table 1](https://ssd.jpl.nasa.gov/doc/Park.2021.AJ.DE440.pdf#page=4) give the reflector coordinates in the lunar principal axes. [NASA NAIF kernels](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/) rotate both into J2000 axes and convert launch times.
4. Solve for the outbound light time to the moving mirror, then the return time to the moving station, with four iterations per leg. Over these few seconds we use local velocities, approximate acceleration of Earth around the Sun and curvature of the station's motion. We include leading [clock, frame and gravitational delay terms](https://amsat-bda.org/files/IERS_Conventions_2003.pdf#page=115) and a [simplified optical delay](https://vmf.geo.tuwien.ac.at/documentation/Boisits_et_al_2020_VMF3o.pdf#page=3) of $0.002416579\,p/\sin(e)$ metres per leg for pressure $p$ in hPa and elevation $e$. This omits detailed refraction, wavelength and humidity effects, site motion, tides and instrument biases.
5. Only now compare each predicted time with the recorded time. The signed residual in metres is $299\,792\,458\,(\Delta t_\text{predicted}-\Delta t_\text{recorded})/2$ for times in seconds. A positive value means the predicted round trip took too long.

## Reproduce the check

Python 3.11 or later can replay both experiments offline from the [inputs](../examples/grasse-geometry.json) and [CSV](../examples/grasse-2024.csv) on one CPU core. No third-party packages are needed for this step.

~~~sh
python3 -B scripts/laser_check.py
python3 -B scripts/laser_check.py --one-start
python3 -B scripts/laser_check.py --steps-per-day 192
python3 -B scripts/laser_check.py --one-start --steps-per-day 192
python3 -B scripts/laser_check.py --simple
~~~

Doubling the step count changed available ranges by under 0.017 m with monthly starts and 0.087 m with a single start. Both counts of closer predictions stayed the same. As a rougher check, the last command uses a simultaneous geometric distance near reflection. The monthly medians become 58.3 m for three bodies and 13.4 m for DE440. This sensitivity to timing is one reason to avoid treating the smaller residuals as pure orbital error.

To verify against the original files, install SpiceyPy 8.5.0 in a Python environment and run the following optional command. The [source reader](../scripts/grasse_source.py) checks SHA-256 digests and caches about 58 MB under `results/ranging/`. Use `--write` only to rebuild the two data files, then run `just paper` to refresh the page and paper.

~~~sh
python3 -B scripts/grasse_source.py
~~~

Observations courtesy of the Grasse MeO team and the POLAC compilation by C. Barache, S. Bouquillon, A. Bourgoin, T. Carlucci and G. Francou, Observatoire de Paris. Ephemerides and orientation kernels courtesy of JPL and NAIF.
