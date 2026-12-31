# Which parts were known?

[One-page result](../academic_paper.pdf) · [Proof of the shape bound](shape-response.md) · [Matter waves under gravity](triangle-wave.md)

**Assessment, 31 December 2026.** Much of this project has identifiable predecessors. The two-arrow reduction is standard mechanics. The drawing of triangle shapes, the exact correspondence for matched Gaussian spring clouds, and the basic quantum interference mechanism also have clear precedents. The most specific research claims to check are the **optimized initial probability rate** and the **explicit gravitational example with a certified time interval**.

## Precedents that change how we describe the result

| Ingredient | Earlier work and its relevance |
| --- | --- |
| Two relative vectors and rotation reduction | [Montgomery, *The Three-body Problem and the Shape Sphere*](https://arxiv.org/abs/1402.0841) explains Jacobi vectors and the geometry of oriented planar triangles. Our disk uses the two normalized inner-product coordinates, dropping the signed area. It describes spatial triangles modulo common rotations and scale. [Drory](https://arxiv.org/abs/2410.14737) develops pair coordinates more generally. |
| Probability distributions of triangle shapes | [Khan, Pumir and Vassilicos, §2](https://arxiv.org/pdf/nlin/0302032#page=3) use relative vectors and an inertia tensor for groups of tracers. [Pumir and Wilkinson](https://arxiv.org/abs/1303.0419) study random strain, Brownian motion and diffusion on a triangle shape sphere. The stochastic forcing and the dimension of their model matter. A cloud of triangles can change shape without stochastic forcing. |
| A disk for three-body events | In momentum space, [Hishikawa's group, §2](https://www.ims.ac.jp/en/about/publication/ann_rev_2007/hishikawa.pdf#page=2) describe the circular Dalitz plot and uniform phase-space reference. Here the analogous variables are squared distances in position space. |
| Gaussian shape density | [Díaz-García and Caro-Lopera, Corollary 4.2](https://arxiv.org/pdf/1009.3168#page=6) give a central shape density from a normalized random Gram matrix. Our spring density follows by integrating a six-dimensional Gaussian along each ray. The $2\times2$ Gram matrix of three independent component pairs has the ordinary Wishart law. Our normalization uses trace and the two disk coordinates. |
| Classical and quantum agreement for springs | [Brodier and Ozorio de Almeida](https://arxiv.org/pdf/quant-ph/0304087#page=1) explain the established classical evolution of a Wigner function for quadratic Hamiltonians. For a Gaussian that function is positive. This already explains why a matched classical cloud works. |
| Quantum mechanics in three distances | [Turbiner, Miller and Escobar-Ruiz, Eq. 25](https://arxiv.org/pdf/1707.01324#page=11) display the radial kinetic operator for rotation-invariant states. Writing a three-body wave in the distances is an established reduction in this sector. |
| Perimetric coordinates and bound states | [Rebane and Yusupov (1990)](https://www.jetp.ras.ru/cgi-bin/dn/e_071_06_1050.pdf#page=2) use correlated exponentials and perimetric integrations. Their [1992 gravitational calculation, Eqs. 16–18](https://www.jetp.ras.ru/cgi-bin/dn/e_075_06_0950.pdf#page=3) gives the simple exponential energy $-15/14$ and a variational ground energy of $-1.071779$. Our even mode gives $-1.071779315616$ in the same units. This cross-check concerns the even mode alone. |
| Error via the wave equation residual | [Lasser and Su, Theorem 4.1](https://arxiv.org/pdf/2103.11783#page=7) give a related integrated residual bound for variational quantum dynamics. Here the proof differentiates the trial wave transported back by the exact unitary group. We do not assume our particular two functions solve their variational equations. |

## What would count as the same result?

**Initial shape response.** Start with a rotationally invariant cloud of labelled triples in three dimensions. Add any symmetric linear velocity field on two Jacobi vectors, or its quadratic quantum phase. Project that field to two coefficients and recover the whole first variation of shape probabilities. In the radial case, among all such pushes at fixed normalized mean squared velocity change $k^2$, the largest absolute initial probability derivative over **all measurable regions of shape space** is $4k/\pi$. The closer-pair event and a difference of squared distances attain it.

The tools behind this statement are classical. In particular the radial calculation can also be obtained by differentiating an angular Gaussian distribution and then optimizing a matrix norm. The orientation-averaging argument explains why the first variation works for general rotation-invariant densities as well. The optimization, its equality case and the broader reduction are what to compare to any earlier assertion under equivalent coordinates.

**Finite-time gravitational example.** Preparing even and odd real waves a quarter turn out of phase is standard interference. What is specific here is a reproducible pair of polynomials for the three-dimensional attractive $1/r$ Hamiltonian, the event AC shorter than BC, a simple sine with an explicit error below half a percentage point through time 10.2, and two implementations of the finite arithmetic. Selecting unusual integer coefficients by itself has little scientific significance. The useful test is whether an independent solver can recover the same initial densities, time-dependent probability and error envelope.

## Search limits

We searched web and arXiv full-text results using combinations of Jacobi and Dragt coordinates, triangle shape sphere and disk, Gaussian and elliptical shape densities, Dalitz plots, tracer triplets, affine strain, quadratic phase, optimal impulse, probability flux, kinetic cost, self-gravitating three-body wave functions, antisymmetric states, perimetric bases and variational residual bounds. We also searched the printed gravitational energy and the odd-mode energy. The table lists the closest sources checked against the calculations.

We did not locate an earlier statement giving the same optimized rate with its attaining push, or the same finite-time probability benchmark. A literature search cannot establish absence. Equivalent results may be filed as shape statistics, quadratic-form inequalities, molecular dynamics or response theory. The appropriate claims here are a derivation, a sharp conditional bound and a reproducible benchmark. Historical priority remains open.

The older point-source approximation has its own [history and identified scalar precedent](shared-gravity-history.md).
