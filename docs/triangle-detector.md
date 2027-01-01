# Finding a fourth body from two relative accelerations

[3D experiment](https://hendler.github.io/threebody/#detector) · [One page](detector.pdf) · [Estimator](../scripts/detector.py) · [Simulated observations](../scripts/detector_lab.py) · [Tests](../scripts/test_pair_detector.py) · [Lean algebra](../formal/Detector.lean)

**Three bodies forming a triangle can locate one hidden point mass outside their plane by comparing their accelerations, unless all three are equally far from it.**

The reason is geometric. Each pair of bodies feels two pulls pointing at the same source. Their difference lies in a plane through the pair and the source. When all three distances differ, three such planes intersect in exactly one point. When just two distances agree, the inverse-square law supplies the missing information. When all three agree, one controlled kick and one extra vector measurement can break the ambiguity.

## What the detector needs

The three known positions $p_i$ are noncollinear. Use a nonrotating frame, consistent length and time units, known internal gravity and **two simultaneous relative acceleration vectors in 3D**, for example A minus B and B minus C. Subtract the known mutual attractions of A, B and C. The third difference follows by adding the first two and changing sign. Any spatially uniform acceleration cancels. Three side lengths or a single photograph do not supply these vectors.

Assume the remaining differences come from **one** exterior point at $s$ outside the observation plane, with unknown $\mu=Gm>0$. The source may move. Neither its velocity nor the acceleration of the frame is required. The conclusion is conditional on this model. A good fit cannot rule out several sources or other forces. No equilateral shape, prescribed spin, small perturbation, remote-source expansion or known source mass is required.

## The exact result

Set $a_i=s-p_i$, $k_i=\mu/\lVert a_i\rVert^3$, $e_{ij}=p_i-p_j$ and $D_{ij}=k_i a_i-k_j a_j$. The last quantity is the measured residual. For cyclic pairs AB, BC, CA,

$$
N_{ij}=e_{ij}\times D_{ij}=(k_j-k_i)(a_i\times a_j),
\qquad N_{ij}\cdot(s-p_i)=0.
$$

Because $s$ is off the plane, the three columns $a_A,a_B,a_C$ are independent. In particular a normal vanishes **exactly** when that pair is equidistant from the source. The observed zero pattern therefore also constrains every alternative off-plane solution.

### Three different distances

Stack the normals as rows in $N$. The determinant is

$$
\det N=(k_B-k_A)(k_C-k_B)(k_A-k_C)
       \det[a_A,a_B,a_C]^2 .
$$

This follows by taking the determinant of the three cyclic cross products, the columns of the cofactor matrix. The result is nonzero. Solve $Ns=(N_{AB}\cdot p_A,N_{BC}\cdot p_B,N_{CA}\cdot p_C)^T$. Once the location is known, compute the three pair differences $b_{ij}$ for a unit gravitational parameter at that point. Their common multiplier is uniquely determined,

$$
\mu=\frac{\sum_{ij} D_{ij}\cdot b_{ij}}{\sum_{ij}\lVert b_{ij}\rVert^2}.
$$

The denominator is positive. This last formula is also the ordinary least-squares scale for a proposed position with noisy observations.

### Two equal distances

Suppose A and B are equidistant and C has a different distance. The two nonzero planes meet on a line through C. Choose either unit direction $n$ on it, set $x=p_A-p_C$ and write $s=p_C+n/t$ with signed inverse range $t\ne0$. Since $n$ and $x$ are independent, the observation

$$
D_{AC}=\alpha n-k_Ax
$$

determines $\alpha$ and $k_A$. Now $\alpha t=k_A-k_C$ and $k_C=k_A\lVert n-tx\rVert^3$. Hence

$$
\boxed{\frac{\alpha}{k_A}=\frac{1-\lVert n-tx\rVert^3}{t}.}
$$

The right side is the negative slope of a secant from zero to $t$ on $g(t)=\lVert n-tx\rVert^3$. This function is strictly convex. Indeed $g''(t)=3\lVert x\rVert^2\lVert n-tx\rVert+3(x\cdot(n-tx))^2/\lVert n-tx\rVert>0$. The negative secant slope decreases strictly across the entire real line, taking the limiting value $3n\cdot x$ at zero. Thus the source has a **unique signed range** for consistent finite data. Bisection suffices. The remaining pair observations check the fit. The scalar equation is useful because intersecting only two planes would leave a line of candidates.

### Three equal distances

Write $o$ for the circumcenter, $r$ for the circumradius and $n$ for the oriented unit normal. The residuals are $D_{ij}=-k e_{ij}$ with common $k>0$. Every choice

$$
s=o+Zn,\qquad \mu=k(r^2+Z^2)^{3/2},\qquad Z\ne0
$$

gives the same readings. No precision increase in these two vectors can select a height or even a side of the plane. A known mass would fix the absolute height but leave the mirror ambiguity. This completes the passive classification.

## One extra measurement at the blind position

Give A a known instantaneous velocity change $u n$ with $u\ne0$. Positions stay continuous, and the velocities of B, C and the exterior source do not jump. Measure the **jump in the one-sided time derivatives of the external A-minus-B acceleration**, after subtracting known internal gravity on each side. This is a change in relative jerk, excluding the actuator impulse itself. It is extra information. The detector does not infer it from one acceleration sample.

For source velocity $v_s$ and observer velocity $v_i$ the derivative of $k_i a_i$ is

$$
k_i(v_s-v_i)-3k_i\frac{a_i\cdot(v_s-v_i)}{\lVert a_i\rVert^2}a_i.
$$

The instantaneous change of B's external jerk is zero. The unknown source velocity cancels in the difference across the kick. With $J$ the relative jerk jump divided by $u$,

$$
W=J+kn=\frac{3kZ}{r^2+Z^2}(s-p_A),\qquad
s=p_A+\frac{\lVert o-p_A\rVert^2}{W\cdot(o-p_A)}W .
$$

Indeed $W$ lies on the line from A through the source, and its projection onto $o-p_A$ is nonzero. Intersect that line with the known normal through the circumcenter. This works on either side. Check both the direction and magnitude against the first equation for $W$ to reject incompatible jumps. A finite-duration push, moving sensors during the push or noisy jerk recovery need their own analysis.

## When to trust the intersection

Here is an a posteriori **position** bound for the three-plane case with exact probe positions. Each corrected pair reading has Euclidean error at most $\epsilon$ in acceleration units. No independence is assumed. If each of two measured differences has error at most $\eta$, their closing difference can have error $2\eta$. Use $\epsilon=2\eta$ unless a sharper bound is available. Use the measured normals $\widetilde N_{ij}$ and stack their unit vectors as rows of $U$. Let $c_{ij}$ be the matching columns of $U^{-1}$ and $\widehat s$ the measured intersection. Define

$$
w_{ij}=\frac{\epsilon\lVert c_{ij}\rVert}{\lVert\widetilde N_{ij}\rVert},
\qquad B=\sum w_{ij}\lVert e_{ij}\rVert.
$$

If the measured system is nonsingular and $B<1$,

$$
\boxed{\lVert\widehat s-s\rVert \le
 \frac{\sum w_{ij}\lVert e_{ij}\times(\widehat s-p_i)\rVert}{1-B}.}
$$

**Proof.** At the true source, the measured unnormalized plane equation has residual $(e_{ij}\times\Delta D_{ij})\cdot(s-p_i)$. The scalar triple product bounds its magnitude by $\epsilon\lVert e_{ij}\times(s-p_i)\rVert$. Normalize, apply $U^{-1}$ and use the triangle inequality. Replace $s-p_i$ by $\widehat s-p_i+(s-\widehat s)$ and move $B\lVert s-\widehat s\rVert$ to the left.

The test can fail near equal distances or near the plane. Failure means that this bound supplies no guarantee. This is an exact-arithmetic result conditional on a valid error budget, excluding mass uncertainty, position uncertainty and roundoff unless accounted for separately. The software uses numerical rank thresholds and reports no noisy result for unresolved planes. The estimates of mass and the two-plane and kick branches have no analogous error guarantee here.

## Simulation tests

Use $G=1$ and three masses of $1/3$ at $A=(0,1/\sqrt3,0)$, $B=(-1/2,-1/(2\sqrt3),0)$ and $C=(1/2,-1/(2\sqrt3),0)$. The hidden mass is 0.4. The instantaneous tests subtract the known three-body forces from the four-body accelerations. The browser directly simulates the same residuals. The inverse function receives no true source coordinates. The error pattern adds $\epsilon/2$ times the positive x, positive y and negative z unit vectors at A, B and C respectively. The pair errors are at most $\epsilon$.

| Source | Pair error budget | Position error in side lengths | Upper bound rounded up |
|---|---:|---:|---:|
| $(0.75,-0.25,1.6)$ | $10^{-5}$ | 0.00208 | 0.00477 |
| $(0.01,-0.003,1.6)$ | $10^{-5}$ | 0.06928 | 0.15666 |
| $(0,0.6,1.6)$ | 0 | below $10^{-10}$ with two planes | — |
| $(0,0,1.6)$ | 0 | unresolved until a kick, then below $10^{-10}$ | — |

The last two small errors are numerical checks on simulated data. To reproduce the kick we change A's normal speed by 0.01 and independently evaluate the four-body and internal jerk formulas on both sides. The tests also cover permutations, translation of the acceleration field, a scalene triangle, the opposite half-space, 90 perturbed inputs and freely evolving four-body samples.

**Positions alone.** Launch the probes with $v_i=(-y_i,x_i,0)$ and the off-center source with velocity $(-0.12,0.07,-0.08)$. Integrate **all four** with Cartesian RK4. Sample only the three known bodies at $-h,0,h$. Use their second differences divided by $h^2$, subtract mutual gravity and intersect the resulting planes. These are raw intersections without an acceleration error budget.

| Sample spacing | Position error | With one disturbed frame |
|---|---:|---:|
| 0.020 | 0.000237 | 0.000340 |
| 0.010 | 0.0000592 | 0.000474 |
| 0.005 | 0.0000148 | 0.00168 |

Each interval uses four substeps, checked against eight. The disturbed frame at $+h$ adds $10^{-10}$ side lengths to each probe along the directions above. Tighter sampling reduces truncation error but amplifies position noise by $1/h^2$. These numbers show why a laboratory claim would need a sensor model.

## What happened to the spin and wobble idea?

For a prescribed, constant external acceleration $q(-x,-y,2z)$ relative to the center, let $\omega_0^2=GM/L^3$ for the triangle alone. A rotating equilateral triangle has $\Omega^2=\omega_0^2+q$. As in the [small-push proof](spinning-triangle.md), vertical changes do not alter pair lengths to first order. The vertical oscillation has $\nu^2=\omega_0^2-2q$. For positive squared frequencies,

$$
q=\frac{\Omega^2-\nu^2}{3}.
$$

Here the two frequencies measure the strength of a particular **steady linear tide**. A distant mass $m$ on the normal gives this field to leading order with $q=Gm/R^3$. The leading tide cannot separate mass from range.

In [the period test](../scripts/detector_period.py) the starting spin balances the true horizontal gravity. This is a controlled consistency check. We give A upward speed $10^{-4}$ and measure the first upward returns to zero of the y component of C minus B and the z component of A minus B. With a 512-step RK4 grid over 6.75 time units, a steady $q=0.01$ gives 0.00999997. Replace the prescribed tide by a fourth body of mass 10 released from rest at $(0,0,10)$. Its initial $Gm/R^3$ is also 0.01. The estimate is now 0.01265864, **26.6% high** relative to launch. The actual $Gm/R^3$ has risen to about 0.02275 at the bob return. The error persists on grid refinement. A period spans a changing field. This is why we changed the measurement.

## Relation to prior work and review status

The motivation came from OpenAI's December 29, 2026 preprint [Sharp phase-volume thresholds for Newtonian explosion and superhyperbolic escape](https://github.com/openai/math/tree/main/preprints/Sharp-phase-volume-thresholds-for-Newtonian-explosion-and-superhyperbolic-escape-December-29-2026) and especially its companion [Tidal observation and steering in the Newtonian N-body problem](https://github.com/openai/math/tree/main/preprints/Tidal-observation-and-steering-in-the-Newtonian-N-body-problem-December-29-2026). In [Paper III, Theorem 2.1](https://github.com/openai/math/blob/main/preprints/Tidal-observation-and-steering-in-the-Newtonian-N-body-problem-December-29-2026/build/main.tex#L370-L421), the inverse problem uses selected multipoles of the potential in one plane and their time derivatives for a known number of straight exterior paths, with distinct nonzero nodes and further hypotheses in space. It can recover velocities, subject to reflection ambiguities. Our calculation assumes **one** point and full vector measurements at three separated sites. It recovers position and gravitational parameter only. The arguments are independent.

[Gomes et al., Section 2.1.2](https://arxiv.org/pdf/2212.09594#page=8) discuss a distant perturber shifting vertical and orbital frequencies. [Lu and Linkha (2025)](https://doi.org/10.1088/1361-6420/adef75) use field measurements, back tracing and multipole expansions for inverse gravimetry. These are precedents for the underlying ideas. The specific claim offered for review is the passive classification for differential readings, the kick at the ambiguous geometry and the conditional error radius. Historical priority is open. The [OpenAI repository](https://github.com/openai/math#readme) describes its released manuscripts as preliminary. This note is also an AI-assisted research draft.

## Reproduction and proof scope

```sh
python3 -B scripts/detector_lab.py
python3 -B scripts/detector_period.py
python3 -B -m unittest discover -s scripts -p 'test_pair_detector*.py'
just proof
just paper
```

[Lean](../formal/README.md) checks determinant, intersection and scalar identities. The strict convexity argument, Newtonian differentiation, measurement assumptions, numerical error bound and tests are outside those kernel checks. The Python and browser implementations use floating-point arithmetic. None of the data above are observations of an actual astronomical source.
