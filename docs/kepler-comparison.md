# When a specialist orbit solver wins

[Kepler comparison](../scripts/kepler_comparison.py) · [Tests](../scripts/test_pair_kepler.py) · [Fitted force model](fitted-orbit.md) · [Experiment inputs](../scripts/curve_lab.py)

Suppose a moon stays near a planet while the pair travels around a faraway star. A specialist method can follow two ideal orbits separately and apply small corrections for the way the two motions interact. That is a strong comparison for this system, especially when the moon starts on an ellipse.

**The specialist gives the smallest errors in this experiment.** At the nominal budget of 64, the initially circular example gives about 1.05 mm of final position error for the fitted-force solver, 381 mm for the sixth-order Hermite solver, and about 0.35 micrometres for the three-kick Kepler method below. Here 0.35 micrometres is 0.00035 mm. All numbers describe numerical solutions of the same synthetic Newtonian system. Measurements, tides, finite radii and other bodies play no part.

## What the comparison counts

Use point masses $(a,b,c)=(1,0.001,0.000001)$ for the star, planet and moon, respectively. In the experiment's units the inner semimajor axis is 0.001, the initial outer distance is 1 and the inclination is $\arccos(0.7)$. The moon starts at the pericenter of its nominal orbit. Measure its final **position vector relative to the planet** after $2\pi\sqrt{0.001^3/(b+c)}$ time units, one period for the isolated inner pair. To report errors in metres, let the outer length unit be one million kilometres. The inner semimajor axis is then 1,000 km.

The table uses the Euclidean norm of the difference from a [Cartesian Taylor reference](../scripts/gap_benchmark.py) using 60-digit decimal arithmetic, degree 24 and 48 steps, checked by refining the grid. The reference is converted to double precision for comparison. Results are rounded, and the smallest errors can vary with floating-point arithmetic. The comparison supplies convergence evidence. It gives no rigorous error enclosure.

| Initial eccentricity | Strang, metres | SABA2, metres | SABA3, metres | Fitted, metres |
|---|---:|---:|---:|---:|
| 0 | 0.0227 | 0.0000776 | 0.00000035 | 0.00105 |
| 0.0001 | 0.0227 | 0.0000777 | 0.00000033 | 0.0840 |
| 0.001 | 0.0227 | 0.0000781 | 0.00000034 | 0.851 |
| 0.3 | 0.0487 | 0.000566 | 0.0000162 | 1,331 |

The nominal budget is the number of uniform steps for the force methods and a cap on interaction kicks for the Kepler methods. Time steps, force evaluations and processor time are distinct costs. The fitted algorithm uses values and time derivatives of the three pair pulls and estimates three curvatures. A kick uses three gravitational fields. Each paired drift below solves two separate Kepler equations, with an iterative root solve for each.

| Budget 64 | Whole steps | Interaction kicks | Paired Kepler drifts | Samples of force and derivative |
|---|---:|---:|---:|---:|
| Hermite 4 or fitted | 64 | — | — | 65 |
| Hermite 6 | 64 | — | — | 67, including startup |
| Strang | 64 | 64 | 65 | — |
| SABA2 | 32 | 64 | 65 | — |
| SABA3 | 21 | 63 | 64 | — |

For SABA3 and budgets 32, 64, 128 and 256 we take 10, 21, 42 and 85 whole steps, respectively. Each step covers the same fraction of the chosen duration within a run. Adjacent drifts are combined. The internal work differs by method. No speed ranking follows from this table.

## Splitting the force

Use Jacobi vectors $r=C-B$ from the planet to the moon, and $y=A-(bB+cC)/(b+c)$ from their mass center to the star. Put $m=b+c$, $p=b/m$, $q=c/m$, $F(z)=z/|z|^3$. During a drift advance the two independent Kepler problems with accelerations $-mF(r)$ and $-(a+m)F(y)$. During a kick hold both positions fixed and advance the velocities by the kick duration times

$$
\begin{aligned}
 K_r&=a[F(y-pr)-F(y+qr)],\\
 K_y&=(a+m)[F(y)-pF(y+qr)-qF(y-pr)].
\end{aligned}
$$

Adding the drift and kick accelerations recovers Newton's equations in the two vectors. Indeed, the displacements from the moon and planet to the star are $y-pr$ and $y+qr$. Subtracting the inner accelerations gives the first equation, and subtracting their mass-weighted mean from the star's acceleration gives the second after restoring the outer Kepler acceleration. The center of mass moves uniformly. The [Jacobi splitting used in Wisdom–Holman methods](https://arxiv.org/abs/1506.01084) exploits the small perturbing potential in this hierarchy.

## Where the kicks occur

Use [Laskar and Robutel's SABA coefficients, equation (45) and Table I](https://arxiv.org/pdf/astro-ph/0005074#page=8) without a symplectic corrector. Within each unit step drift up to the next listed time, kick with the corresponding weight and finally drift to time one. Multiply these time fractions by the duration of a whole step.

| Rule | Kick times | Weights |
|---|---|---|
| Strang (SABA1) | $1/2$ | $1$ |
| SABA2 | $1/2\pm\sqrt3/6$ | $1/2,1/2$ |
| SABA3 | $1/2-\sqrt{15}/10,1/2,1/2+\sqrt{15}/10$ | $5/18,4/9,5/18$ |

These are Gauss–Legendre nodes and weights. For example the three-node rule integrates the first-order perturbation through degree five in the step's time coordinate. The SABA3 modified Hamiltonian has terms of orders $\varepsilon h^6$ and $\varepsilon^2h^2$ for step $h$ and perturbation strength $\varepsilon$. The quadratic term in the perturbation matters. Calling SABA3 generally sixth order would overstate its guarantee.

## The elliptic drift

For either drift let the initial vector be $x$, velocity $v$, gravitational parameter $\mu$, and $R=|x|$. Write $A_0=(2/R-|v|^2/\mu)^{-1}$, $n=\sqrt{\mu/A_0^3}$, $c_0=1-R/A_0$, $s_0=x\cdot v/\sqrt{\mu A_0}$. The increment $z$ of eccentric anomaly over time $t$ satisfies

$$
 z-c_0\sin z+s_0(1-\cos z)=nt .
$$

This follows by differencing Kepler's equation with $c_0=e\cos E_0$, $s_0=e\sin E_0$. For $e<1$ the left side is strictly increasing, with derivative at least $1-e$. The solution lies within 2 of $nt$ by the sine difference bound. The code brackets Newton iterations and evaluates $1-\cos z$ as $2\sin^2(z/2)$. With $D=A_0(1-\cos z)$ the usual two-body propagation gives

$$
 x_1=(1-D/R)x+[t+(\sin z-z)/n]v,\qquad
 v_1=-\frac{\sqrt{\mu A_0}\sin z}{R|x_1|}x+
 (1-D/|x_1|)v .
$$

The implementation requires bound, nonradial drift states and stops on detected degeneracy or failed iteration. Large kicks or close encounters can invalidate these conditions. The method's advantage depends on a useful split into two almost independent Kepler motions. The four starting eccentricities in this table do not establish a ranking for general three-body systems. At very fine resolution roundoff can dominate, and measured errors can rise under refinement.

## Reproduce

Run from the repository root.

```sh
python3 -B -m unittest discover -s scripts -p 'test_pair_kepler.py'
PYTHONPATH=scripts python3 -B - <<'PY'
from curve_lab import ECCENTRICITIES, experiment, results
from kepler_comparison import RULES, miss

for e in ECCENTRICITIES:
    ref = experiment(e)["ref"]
    errors = [miss(e, 64, ref, rule) for rule in RULES]
    print(e, *errors, results(e, 64)["fitted"])
PY
```
