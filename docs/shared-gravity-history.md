# Was the shared gravity rule already known?

[One-page note](../shared-gravity.pdf) · [Geometric proof and Jupiter data](jupiter.md) · [Lean](../formal/Shared.lean) · [Try it](https://hendler.github.io/threebody/#jupiter)

**Verdict, 31 December 2026.** The scalar optimum was published by 1950. The gravity formula follows from it by a short geometric argument. We found no earlier explicit statement of the same inverse-square problem in the sources checked. That leaves the date of the first gravitational application open. We present it as a corollary of classical approximation theory.

## What exactly would count as a match?

One fixed Newtonian point source lies outside a closed ball of possible **receiver** positions. Choose one vector, without prescribing its size or direction, to minimize the largest Euclidean error divided by the **true acceleration magnitude at each receiver**. The objective concerns one instant. An earlier result with equivalent variables or a more general theorem covering this case would also matter.

### What was known by 1950

For a positive number $z$ known only to lie in $[L,U]$, choose $k$ to minimize the maximum of $|k-z|/z$. The unique choice is $2LU/(L+U)$, the harmonic mean. Its worst error is $(U-L)/(U+L)$ by substitution.

- G. Pólya, [*On the Harmonic Mean of Two Numbers*](https://doi.org/10.2307/2305170), *American Mathematical Monthly* **57** (1950), 26–28. The [issue contents](https://www.jstor.org/stable/i314800) verify the citation.
- M. Aissen, [*Means and the Minimization of Errors*](https://nvlpubs.nist.gov/nistpubs/jres/72B/jresv72Bn1p1_A1b.pdf#page=1) (1968). Page 1 explicitly credits Pólya, gives the formula and derives endpoint balancing in equations (1)–(2). [Table 1](https://nvlpubs.nist.gov/nistpubs/jres/72B/jresv72Bn1p1_A1b.pdf#page=2) distinguishes dividing by the true value from dividing by the estimate, which gives the arithmetic mean. Reference 2 on page 4 identifies the 1950 paper. This open text is the basis for the attribution. We did not have the full 1950 article.

### What the geometry adds

A scalar range alone cannot control a change of direction. For example, a radial field of constant magnitude has equal pulls along the central diameter, yet its arrows elsewhere point in different directions.

For gravity, normalize the source distance and central magnitude to one. Let $e$ be the unit vector from source to center, $r=R/D<1$, $p=1-r$ and $q=1+r$. Write $g$ for the true acceleration and $g_0$ for its central value. The [geometric proof](jupiter.md#why-only-two-points-matter) gives the entire error curve for every real multiplier $k$,

$$
\max_{\|x-e\|\le r}\frac{\|k g_0-g(x)\|}{\|g(x)\|}
=\max\{|1-kp^2|,|1-kq^2|\}.
$$

A sideways component increases both endpoint errors. We may therefore use Pólya's scalar rule with $L=q^{-2}$ and $U=p^{-2}$. It gives $k_*=1/(1+r^2)$ and $E_*=2r/(1+r^2)$. This substitution and the off-axis proof are our derivation. We do not attribute a gravity theorem to Pólya.

### A second route through numerical linear algebra

The same formula follows from the standard bound for one Richardson iteration. See [D. Bindel (2016), §4.2.1, page 7](https://www.cs.cornell.edu/~bindel/class/cs6210-f16/lec/2016-11-07.pdf#page=7) and the [Chebyshev minimax formulation, equation (4)](https://www.siam.org/publications/siam-news/articles/five-key-concepts-that-shaped-iterative-solution-methods-for-linear-systems/). The following change of variables connects those results to this problem.

In a plane containing $x$ and $e$, take $e=(1,0)$, $x=(a,b)$, $t=\|x\|$, $\rho=\|x-e\|$. Define the symmetric matrix

$$
A=t\begin{pmatrix}a&b\\b&2-a\end{pmatrix}.
$$

Then $Ae=tx$, so the relative error is $\|(I-kA)e\|$ by expanding its square. The eigenvalues $t(1\pm\rho)$ lie in $[p^2,q^2]$. Thus $\|I-kA\|_2$ is bounded by the larger endpoint error. The two axial receivers realize the endpoints on $e$, making that bound sharp over the ball. The usual optimal Richardson step is $2/(p^2+q^2)$. This argument uses an existing matrix result and a two-dimensional change of coordinates. [Lean](../formal/Shared.lean) checks the direct algebraic proof.

## Closest gravitational precedents

| Source | What it covers | Where the question differs |
|---|---|---|
| Salmon and Warren, [1992 preprint §4.3](https://lss.fnal.gov/archive/other/ccsf-28-92.pdf#page=11), [published 1994](https://doi.org/10.1006/jcph.1994.1050) | Worst relative force error under rules for accepting multipole approximations. They investigate two extreme source masses and a collinear receiver. | They vary the source distribution for a prescribed approximation. Here the source is fixed and the vector is adjustable. |
| Dehnen, [2014, equation (10), §4.2.2 and Fig. 6](https://link.springer.com/article/10.1186/s40668-014-0001-7) | One particle acting on a group. Equation (10) bounds absolute force error from truncating the expansion. Figure 6 also examines relative errors. | The ball problem optimizes one constant vector against pointwise relative error. |
| Martínez-Sánchez, [MIT 16.512, lectures 35–36, page 3](https://ocw.mit.edu/courses/16-512-rocket-propulsion-fall-2005/b0b082753985a3c02eb408af4d5a46a4_lecture_35_36.pdf#page=3) | In the planet's frame, the solar term is the difference of two accelerations. | This explains why copying the planet's solar pull works. A uniform term cancels in relative motion. A varying field leaves a tidal term. |

**What our experiment adds.** In the [100-observation replay](jupiter.md), dropping the solar pull on the two outer moons gave a median miss of 84.91 milliarcseconds. Copying Jupiter's pull and using the optimal constant both gave 51.47. Their predictions differed by less than 0.003 milliarcseconds at the stored precision. The observations support retaining the common acceleration in this comparison. They do not resolve an advantage from the scaling, establish faster computation or bound drift.

## How to check the search

The [OpenAlex search log](shared-gravity-search.tsv) records the exact six searches, five forward-citation lookups, counts and returned work IDs. Use each row's first two columns as a parameter and value on the [OpenAlex works endpoint](https://api.openalex.org/works), requesting all pages. The index changes over time.

- The searches returned **158 distinct records**. Citation lookups added **36** after deduplication by work ID. We screened titles for relevance, then checked the closest sources in detail. The 194 records include incidental keyword hits.
- The citation seeds were Pólya, Aissen, [Metcalf (1976)](https://doi.org/10.1016/0021-9045(76)90111-8), [Porta and Stolarsky (1987)](https://doi.org/10.1016/0022-247x(87)90347-7) and [Wassell (2002)](https://doi.org/10.1007/bf03024619).
- Additional web and arXiv searches covered particle-to-cell force bounds, monopoles, uniform electric and gravitational fields, radial stretching, angular distance, interval arithmetic, relative Chebyshev centers and optimal Richardson parameters.

Indexing, terminology and access limit this evidence. In particular, the searches cannot exclude an earlier textbook exercise, a result under different variables or unpublished work. Finding a matching statement would change the historical attribution. The derivation and numerical comparison can be checked independently.
