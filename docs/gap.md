# How can two very distant pulls use one distance calculation?

Imagine a star pulling on both members of a close pair. Much of the pull is shared. Its **difference** changes the pair's orbit. If a computer rounds both large pulls before subtracting, it may lose most of the difference. Starting with the short arrow between the pair avoids that loss.

[Python model](../scripts/gap.py) · [Calculation and comparisons](../scripts/gap_benchmark.py) · [Exact formula and sharp bound](symmetric-tide.md) · [Lean scope](../formal/README.md)

This is a second experiment, separate from the [turning-force integrator](fitted-orbit.md). Here the time stepper stays fixed. We change how it evaluates gravity. Label the close pair A and B, and call the distant body C. Use consistent length and time units and absorb the gravitational constant into the masses.

## Two vectors give the complete motion

Use the half-gap $p=(B-A)/2$ and the arrow $R$ from the pair's center of mass to C. Write $m=m_A+m_B$, $M=m+m_C$, $\delta=(m_A-m_B)/m$ and $z=R-\delta p$. Then $z$ points from the midpoint to C. For $F(x)=x/|x|^3$ set

$$
H=\frac{F(z+p)+F(z-p)}2,\qquad T=\frac{F(z+p)-F(z-p)}2.
$$

Newton's equations reduce to

$$
\boxed{\ddot p=-\tfrac18m F(p)-m_C T,\qquad \ddot R=-M(H+\delta T).}
$$

Indeed the acceleration of B relative to A is $-m F(2p)-2m_C T$. The acceleration of C relative to the mass-weighted pair is $-M$ times the weighted mean of the two pulls. All three masses respond. To recover positions, move the overall center along its straight line, subtract $(m_C/M)R$ to get the pair's center, then add $-2m_Bp/m$, $2m_Ap/m$ or $R$ to that point. Use the same linear formulas for velocities. The model has no preferred plane.

## One square root for the two outer pulls

Let

$$
L^2=|z|^2+|p|^2,\qquad s=2(p\cdot z)/L^2 .
$$

The two squared distances to C are $L^2(1\pm s)$. The following symmetric matrix is exact for all noncollision states,

$$
\binom{H}{T}=L^{-3}
\begin{pmatrix}E&-sB\\-sB&E\end{pmatrix}\binom{z}{p},
\qquad E\mp sB=(1\pm s)^{-3/2}.
$$

When $|s|\le10^{-3}$, take $q=s^2$ and use

$$
E_5=1+q(15/8+315q/128),\qquad
B_5=3/2+q(35/16+693q/256).
$$

These give both pulls using one square root for $L$. The internal attraction still needs $|p|$. At $s=0$ the shared expression is exact. Outside the cutoff we use the [symmetric identity](symmetric-tide.md), which retains both exact distances. That identity uniquely minimizes worst-case cancellation in a specified family of constant blends. It also handles the dual case where $z$ is smaller than $p$.

**Relative series error below $10^{-17}$ in both fields.** This is a truncation bound in exact arithmetic. For $a=|z+p|$, $b=|z-p|$, expand the squared norm,

$$
4|T|^2=\frac{4|p|^2+(a-b)^2(a^2+ab+b^2)/(ab)}{(ab)^3}.
$$

Since $ab\le L^2$, $|T|\ge |p|/L^3$. Swapping $p,z$ interchanges $H,T$, so $|H|\ge |z|/L^3$. Also $|s||z|\le2|p|$ and $|s||p|\le2|z|$. Hence each relative error is at most $|E-E_5|+2|B-B_5|$. A vanishing field is exactly zero in the series. With $c_0=1$, $c_{j+1}/c_j=1+1/(2j+2)$, the binomial series have coefficients $c_{2j},c_{2j+1}$. For $j\ge6$ the ratio $c_{j+2}/c_j\le8/7$. Summing the two geometric majorants gives

$$
\frac{(c_6+2c_7)|s|^6}{1-8s^2/7}\le9.217\times10^{-18}.
$$

The [rational check](../scripts/gap_benchmark.py) evaluates this last bound. Rounding, cancellation between physical terms in the net acceleration and time integration are separate. The truncated force can change energy. The code uses ordinary binary64, needs well-scaled input and cannot recover a short arrow already lost in rounded absolute positions. Keep the close pair explicit and change chart before another pair becomes tight. Collisions require separate treatment.

## Does this help an actual integration?

Run `python3 -B scripts/gap_benchmark.py`. All four columns use the same two vectors, initial values and 512 classical fourth-order Runge–Kutta steps. Direct evaluates and subtracts the two fields. Battin uses the established [Encke correction](https://arxiv.org/pdf/2010.13907#page=2) with the shorter arm as reference and reuses the length ratio for the mean. Symmetric uses the exact identity. Shared uses the series inside its cutoff. Lengths are dimensionless. The error is the norm of the final error in the B-minus-A vector divided by the initial separation. The table gives medians over eight tilted, unequal-mass releases for each ratio.

| Initial outer distance / gap | Direct | Battin | Symmetric | Shared |
|---:|---:|---:|---:|---:|
| 1,000 | 2.76e−12 | 2.76e−12 | 2.76e−12 | 2.76e−12 |
| 1 million | 2.63e−12 | 2.76e−12 | 2.76e−12 | 2.76e−12 |
| 1 billion | 5.76e−9 | 2.76e−12 | 2.76e−12 | 2.76e−12 |
| 1 trillion | 3.09e−6 | 2.76e−12 | 2.76e−12 | 2.76e−12 |

The outer mass and distance start at one. The pair mass is $12d^3$ for gap $d$, with eight mass splits, phases and inclinations defined in `tilted`. The final time is 0.5. An independent 60-digit Cartesian Taylor calculation of degree 20 with 12 steps supplies the reference, repeated with 72 digits, degree 24 and 16 steps. The script checks agreement. This is a numerical comparison. Extreme hierarchies expose rounding, and the mass choices deliberately keep the inner timescale fixed.

**Check with a known solution.** For an equal binary use initial $2p=(d,0,0)$, $R=(1,0,0)$, $m_C=1$, $u=d^2/4$ and

$$
m=\frac{d^3(3+u)}{(1-u)^2-d^3(1+u)},\qquad \omega^2=(1+m)(1+u)/(1-u)^2 .
$$

Start both vectors rotating with this angular speed. Substituting collinear fields into the two equations gives $\ddot p=-\omega^2 p$ and $\ddot R=-\omega^2 R$. By rotation invariance this is an exact rigid solution. After one radian with $d=10^{-9}$, direct gave $1.57\times10^{-7}$, shared $1.18\times10^{-13}$ and Battin $1.17\times10^{-13}$. With $d=10^{-3}$ direct was slightly better. Platform rounding can change these figures.

At large ratios the shared calculation matched the stabilized methods to the displayed precision on the tilted runs while using one fewer square root in the outer force when the shortcut applied. No wall-time advantage follows from an operation count alone. This tests numerical accuracy of Newtonian point masses, with no claim about ephemerides or measurements. Relative coordinates, cancellation avoidance and binomial expansions are established tools. The candidate contributions are the [fixed-weight result](symmetric-tide.md), the shared expression with simultaneous field error control and the reproducible comparison.
