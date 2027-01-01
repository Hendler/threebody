# What survives Newtonian gravity?

Use the [same Gaussian, coordinates and energy budget](focus.md#the-experiment) as the spring experiment. The three particles are labelled, with mass and $\hbar$ set to one. Let $P$ be the probability of finding C closer to A in a single measurement. Use the [self-adjoint internal Hamiltonian](triangle-wave.md#the-operator-and-the-domain)

$$
H_g=-\tfrac12\Delta_z-gV,\qquad V=1/BC+1/AC+1/AB,\qquad g\ge0.
$$

For weak attraction the [first-order calculation](weak-gravity.md) gives the change in every optimal push on a fixed finite time interval. The spring optimum need not hold here. Two inequalities give a check on a gravity solver without a spatial grid. Write $P_{\max}$ for the supremum over time and all quadratic pushes with $\|S\|_F^2\le6k^2$.

* At **every** time, $P\le U(k)=(1+\sqrt{1-(1+k^2)^{-3}})/2$.
* Use the phase $k X\cdot Y$ and measure at $t_*=1/\sqrt{1+k^2}$. With $F(k)=1/2+(\arctan k+k/(1+k^2))/\pi$ and $D$ defined below,

$$
\boxed{1-\left(\sqrt{1-F(k)}+gDt_*\right)^2
\le P(kJ,t_*)\le P_{\max}\le U(k).}
$$

At $g=1$ this guarantees **over 95.8%** for $k=10$ and **over 99.35%** for $k=25$. These are fast, high-energy launches. At $k=1$ the lower estimate is vacuous, while the upper bound is about 96.77%. The force can be strong at close range. The estimate benefits from the short elapsed time at high strength. It does not settle optimality under gravity. For a different low-energy test with a narrow error band, use the [interference experiment](triangle-wave.md).

## An upper bound from swapping labels

Swap A and B with $L(X,Y)=(-X,Y)$. This commutes with the evolution and exchanges the two sides of the event, up to a null set. So the states launched with phases $S$ and $LSL$ yield probabilities $P$ and $1-P$. Their overlap is constant in time. The [pure-state trace distance](https://qi.ruhr-uni-bochum.de/qit18/qit18.pdf#page=60) gives

$$
|2P-1|\le\sqrt{1-|\langle\psi_S,\psi_{LSL}\rangle|^2}.
$$

Indeed the difference of their two rank-one projections has the two opposite eigenvalues given by this square root and its negative on their span when independent. The trace against any event projector lies between them. Coincident rays give zero difference.

Let $B$ denote the off-diagonal three-by-three block of the symmetric matrix $S$. Initial phases differ by $2X^\top B Y$. Take the expectation of its complex exponential under independent centered $X,Y$ of covariance $I_3/2$. Integration in $X$ gives $\exp(-|BY|^2)$, and integration in $Y$ gives $\det(I+B^\top B)^{-1/2}$. Since $2\|B\|_F^2\le6k^2$, the arithmetic-geometric mean of the three eigenvalues bounds the determinant by $(1+k^2)^3$. This proves the ceiling even for other unitary evolutions that respect this swap. For $S=kJ$ equality holds in the determinant estimate.

## A lower bound from the cost of omitting gravity

Let $\varphi(t)$ be the free solution after this push. Multiply it by the spatially constant phase $\exp(i g\int_0^t\langle V\rangle_{\varphi(s)}\,ds)$. Its Schrödinger residual for $H_g$ has norm $g$ times the standard deviation of $V$ in the free state. Integrating the residual after applying the inverse unitary bounds the state error by the time integral of that norm. The freely evolved Gaussian stays in the domain and all the variances below are finite.

Each pair displacement is an isotropic Gaussian triple. Write $\lambda=\sqrt{1+k^2}$ and $r=\lambda t$. Its component variance for BC, AC and AB respectively is

$$
s_\pm^2=1+r^2\pm\sqrt3(k/\lambda)r,\qquad s_0^2=1+r^2 .
$$

This follows by expanding the free covariance of $X,Y$ from $z(t)=z_0+t(kJz_0+\xi)$. For a three-dimensional Gaussian of component variance $s^2$, radial integration gives mean inverse distance $\sqrt{2/\pi}/s$ and mean squared inverse distance $1/s^2$. The triangle inequality for the centered random variables gives

$$
\int_0^{t_*}\operatorname{sd}_{\varphi(t)} V\,dt
\le\frac{\sqrt{1-2/\pi}}{\lambda}
\int_0^1 (s_+^{-1}+s_-^{-1}+s_0^{-1})\,dr\le D/\lambda.
$$

The sum of the first two integrands increases with $k/\lambda$ by convexity, so substitute 1. Complete the squares $(r\pm\sqrt3/2)^2+1/4$ and integrate,

$$
D=\sqrt{1-2/\pi}\left[\operatorname{arsinh}1+
\operatorname{arsinh}(2+\sqrt3)+\operatorname{arsinh}(2-\sqrt3)\right]
\approx1.913202 .
$$

Project both waves onto **failure**. The free norm there is $\sqrt{1-F(k)}$ by the [finite-time theorem](focus.md). Adding the state error bounds the gravitational failure amplitude. Squaring gives the stated result, with a probability shortfall of order $k^{-2}$ for fixed $g$. This last step matters because direct probability comparison loses a power of $k$.

Reproduce the rounded numbers with `python3 -B scripts/focus.py`. The estimates are analytic. The code evaluates the formulas in floating point.
