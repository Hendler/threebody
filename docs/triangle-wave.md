# A two-arrow Hamiltonian and a one-sine prediction

[Interactive wave](https://hendler.github.io/threebody/#quantum) · [Gravity bounds for Gaussian launches](focus-gravity.md) · [Initial shape response](shape-response.md) · [Exact arithmetic](../scripts/triangle_wave.py) · [Lean](../formal/README.md)

The two arrows describe a complete internal configuration. A classical state also needs the two momenta. A quantum state assigns a complex amplitude to **every** pair of arrows. The shape disk displays one marginal distribution of that state.

For the two specific waves defined below, let $P_\pm(t)$ be the exact chance that AC is shorter than BC. In the stated units, for $0\le t\le10.2$,

$$
\boxed{\left|P_\pm(t)-\left(\frac12\pm0.1364\sin(0.619\,t)\right)\right|
\le 0.00001+0.00046\,t <0.005.}
$$

The two initial position densities agree everywhere. At $t_*=\pi/(2\cdot0.619)\approx2.538$, the exact probabilities differ by **more than 27 percentage points**. The interval covers a little over one cycle of the formula. Periodicity of the full system is not assumed.

## One Hamiltonian

Let $u=A-C$, $v=B-C$ and $a=|v|$, $b=|u|$, $c=|u-v|$. Write $R_{\rm cm}$ for the center of mass and $M=m_A+m_B+m_C$. Recover

$$
C=R_{\rm cm}-(m_Au+m_Bv)/M,\qquad A=C+u,\qquad B=C+v .
$$

For total momentum $P$, let $p=P_A-m_AP/M$ and $q=P_B-m_BP/M$. Then $P_C-m_CP/M=-p-q$. Substitution into $\sum_i P_i\cdot {\rm d}r_i$ gives $P\cdot{\rm d}R_{\rm cm}+p\cdot{\rm d}u+q\cdot{\rm d}v$, so these are conjugate pairs. The kinetic energy splits into $|P|^2/(2M)$ and the relative part. For positive masses,

$$
H_{\rm int}=\frac{|p|^2}{2m_A}+\frac{|q|^2}{2m_B}+\frac{|p+q|^2}{2m_C}+V,
\qquad V=-G\left(\frac{m_Bm_C}{a}+\frac{m_Cm_A}{b}+\frac{m_Am_B}{c}\right).
$$

The last kinetic term is the motion of C. The center moves uniformly for these pair forces. With three unit masses and $G=1$,

$$
\boxed{H_{\rm int}=|p|^2+|q|^2+p\cdot q-1/a-1/b-1/c.}
$$

**Classical evolution.** In these units $\dot u=2p+q$, $\dot v=p+2q$, $\dot p=-\nabla_u V$ and $\dot q=-\nabla_v V$. Equivalently evolve $(-v,u)$ and their velocities, as in the [3D solver](../web/triangle.js). The third directed side $v-u$ follows at each step. With external accelerations $f_A,f_B,f_C$, add $f_A-f_C$ and $f_B-f_C$ to the relative accelerations and $\sum m_i f_i/M$ to the center acceleration. A position-dependent external field may couple center and relative motion.

**Quantum evolution.** Substitute $p=-i\hbar\nabla_u$, $q=-i\hbar\nabla_v$. With $\hbar=1$ the internal equation is

$$
i\partial_t\psi=(-\Delta_u-\Delta_v-\nabla_u\cdot\nabla_v+V)\psi .
$$

The center also has a free Schrödinger equation. A product with any common normalized center packet suffices for this experiment. A general state can entangle center and internal motion. The equivalent Jacobi form in the [Gaussian example](focus.md) diagonalizes the kinetic term by taking $X=(u-v)/\sqrt2$, $Y=-(u+v)/\sqrt6$.

The model uses nonrelativistic, distinguishable particles with the same mass $m$, omitting spin and environmental coupling. The interaction is Newtonian $1/r$. Only the matter wave is quantized. The superposition mixes exchange parities, so it would require additional degrees of freedom or a different preparation for identical particles with fixed exchange symmetry. In physical units use length $\hbar^2/(Gm^3)$, energy $E_0=G^2m^5/\hbar^2$ and time $\hbar/E_0$. No astronomical measurements enter.

## The operator and the domain

On the internal Cartesian space $\mathbb R^6$, take the self-adjoint Hamiltonian on $H^2$. To see why that domain works, rotate Jacobi coordinates for each pair so its distance is a positive multiple of $|X|$. Apply the 3D Hardy inequality $\|g/|X|\|_2\le2\|\nabla_Xg\|_2$ at fixed $Y$ and integrate over $Y$. The gradient has arbitrarily small relative bound with respect to the Laplacian, by the Fourier multiplier inequality. The finite potential sum thus has relative bound zero. Apply [Kato–Rellich](https://link.springer.com/article/10.1007/s13373-018-0118-0). This gives unitary evolution for both signs of the interaction.

The trial functions are polynomials in distances times a decaying exponential. Their first derivatives are locally bounded, though their direction may jump at collisions. Weak second derivatives grow at worst as a sum of inverse pair distances locally, which is square integrable in three transverse dimensions. Removing tubes of radius $\epsilon$ around pair coincidences gives boundary terms vanishing as $O(\epsilon^2)$ against compact test functions. Exponential decay controls the tails. This specifies the Cartesian domain even at collinear shapes. We impose no extra boundary conditions at the rim of the disk.

For a wave invariant under simultaneous rotations, three distances are sufficient. The full dynamics preserve that subspace. For each distance the sum over particle coordinates of the squared gradient is 2 and the Laplacian is $4/a$ for distance $a$. The gradients of $b,c$ overlap at A, producing $\cos A$. Applying $-\tfrac12(\Delta_A+\Delta_B+\Delta_C)$ to a translation-invariant function gives

$$
Hf=-\sum_{\rm cyclic}\left(f_{aa}+\frac{2}{a}f_a+
\frac{b^2+c^2-a^2}{2bc} f_{bc}+\frac{f}{a}\right).
$$

This standard radial operator also appears in [Turbiner, Miller and Escobar-Ruiz, Eq. 25](https://arxiv.org/pdf/1707.01324#page=11). Rotation invariance of these waves is an assumption about the preparation. A general internal wave still depends on six coordinates.

## Two explicit starting waves

In the rest of this note lower-case $x,y,z$ denote perimetric lengths. They differ from the two disk coordinates, written $d_1,d_2$ below.

$$
s=\frac{a+b+c}{2},\qquad (x,y,z)=(s-a,s-b,s-c),\qquad
(a,b,c)=(y+z,z+x,x+y).
$$

Then $s=x+y+z$ and the triangle inequalities become $x,y,z\ge0$. The event $b<a$ is $y>x$. Integrate out the direction of the first arrow and the azimuth of the second. Replacing their angle by $c$ gives $8\pi^2 abc\,{\rm d}a\,{\rm d}b\,{\rm d}c$. The linear map above has determinant 2 in absolute value. Absorb the common $16\pi^2$ into the wave normalization. Every inner product below uses

$$
{\rm d}\mu=abc\,{\rm d}x\,{\rm d}y\,{\rm d}z .
$$

Form $F=p(x,y,z)e^{-\lambda s}$ for each row, then divide by $\sqrt{\int F^2{\rm d}\mu}$ to obtain $U$ or $W$.

| Mode | Exchange A and B | Degree | Decay $\lambda$ | Reference energy $E$ |
| --- | --- | ---: | ---: | ---: |
| $U$ | even | 8 | $8/5$ | $-5359/5000$ |
| $W$ | odd | 7 | $2/3$ | $-283/625$ |

The [coefficient file](../examples/triangle-wave.json) fully defines the polynomials. Each even row $[i,j,k,c_0]$ adds $c_0$ times the sum over **distinct** permutations of $x^iy^jz^k$. Each odd row adds $c_0(x^iy^j-x^jy^i)z^k$. The 41 and 50 rows are fixed. They define an example, with no assumption that the modes are exact eigenfunctions.

To reproduce the choice, [design_wave.py](../scripts/design_wave.py) uses one inverse iteration in each symmetry sector. For the indicated basis functions $\phi_i$ form $K_{ij}=\langle(H-E)\phi_i,(H-E)\phi_j\rangle$. Solve $Kc=h$ with $h_i=\langle\phi_i,\phi_1\rangle$, using the constant seed or $y-x$ times the exponential. Use rational moment approximations, 64-digit elimination, scale the first coefficient to absolute value $10^{12}$ and round. Orient each polynomial to integrate positively on $y>x$. The degrees, decays and energies were chosen by trying small bases for a low residual over one oscillation. The subsequent verification takes just the published integers and rational constants as input.

## Why a sine works here

Prepare $\psi_\pm(0)=(U\pm iW)/\sqrt2$. The functions are real and orthonormal by parity. Their common initial density is $(U^2+W^2)/2$. Use as a trial evolution

$$
\chi_\pm(t)=\frac{e^{-iE_U t}U\pm i e^{-iE_W t}W}{\sqrt2}.
$$

Multiplication gives $|\chi_\pm|^2=(U^2+W^2)/2\pm U W\sin(\omega t)$, where $\omega=E_W-E_U=619/1000$. On $y>x$ the first term integrates to $1/2$. The overlap

$$
I=\int_{y>x}UW\,{\rm d}\mu=0.136393145469844\ldots
$$

is the amplitude. Both $\chi_\pm$ are normalized at every time. For a statistical 50/50 mixture the interference cancels. In fact its exact event probability is $1/2$ at **every** time, since exchange commutes with $H$, swaps the two prepared states and interchanges the event and its complement up to a null set. Only the approximate mixture's full map is held stationary.

### Error against exact evolution

Let $R_U=(H-E_U)U$ and $R_W=(H-E_W)W$. They retain opposite parities. Thus

$$
\|(i\partial_t-H)\chi_\pm\|^2
=\frac{\|R_U\|^2+\|R_W\|^2}{2}=\varepsilon^2 .
$$

Differentiate $e^{iHt}\chi_\pm(t)$ and integrate. Unitarity and the common starting state give $\|\psi_\pm(t)-\chi_\pm(t)\|\le t\varepsilon$ for $t\ge0$. This is a direct residual estimate. See also [Lasser and Su](https://arxiv.org/abs/2103.11783) on error estimates for variational dynamics.

For any event, let $(a_1,b_1)$ and $(a_2,b_2)$ denote the norms on the event and its complement for the exact and trial states, respectively. Both pairs have squared length one. With $D=(a_1-a_2)^2+(b_1-b_2)^2$, expand

$$
4[D-(a_1^2-a_2^2)^2]=D^2+
[(a_1-a_2)(b_1+b_2)+(b_1-b_2)(a_1+a_2)]^2.
$$

So the probability error is at most $\sqrt D$, which is at most the wave distance by the reverse triangle inequality on each part. This avoids a factor of two. It controls **integrated probabilities** of regions, including regions in the shape disk. It gives no pointwise bound on brightness.

[Python](../scripts/triangle_wave.py) and [a separate Lean calculation](../formal/WaveCheck.lean) check with rational arithmetic that

$$
0.13639<I<0.13640,\qquad
\varepsilon<46/100000 .
$$

Hence rounding the amplitude adds less than $10^{-5}$. At $t=10.2$ the total upper bound is $0.004702$, or **0.4702 percentage points**. At the first peak of the approximation $t_*<2.54$ (use $\pi<22/7$), one exact probability exceeds $63.5\%$ and the other is below $36.5\%$. The lab uses the unrounded amplitude and displays a radius rounded upward to include the last percentage digit. The analytic bound concerns the stated mathematical quantities. Floating-point drawing, clock rounding and individual random outcomes are separate.

### How to verify the integrals

**1.** For a monomial $x^iy^jz^k$ let $n=i+j+k$. With factor $e^{-\kappa s}$ the octant integral is $i!j!k!/\kappa^{n+3}$. To integrate over $y>x$, Python substitutes $y=x+w$ and expands. Lean multiplies the full answer by $2^{-(i+j+1)}\sum_{r=i+1}^{i+j+1}\binom{i+j+1}{r}$. This is the integral of a beta density in $x/(x+y)$ up to $1/2$, obtained by differentiating the binomial tail.

**2.** Compute the residual numerator $N=abc\,e^{\lambda s}(H-E)(p e^{-\lambda s})$. Use $D_a=(-\partial_x+\partial_y+\partial_z-\lambda)/2$ and cyclic variants. Clearing denominators makes $N$ polynomial since $abc\cos A=a(bc-2yz)$. The squared residual divided by the squared norm of the unnormalized state is

$$
\frac{\displaystyle\int \frac{N^2}{abc} e^{-2\lambda s}\,{\rm d}x\,{\rm d}y\,{\rm d}z}
{\displaystyle\int abc\,p^2 e^{-2\lambda s}\,{\rm d}x\,{\rm d}y\,{\rm d}z}.
$$

**3.** For the inverse weight set $(X,Y,Z)=(x,y,z)/s$ on the simplex $\Delta$, with $Z=1-X-Y$. These capital letters here are scalar fractions. The Jacobian is $s^2$. Use $2=(1-X)+(1-Y)+(1-Z)$ to split the triple denominator. For $n>0$ the integral of the same monomial with weight $e^{-\kappa s}/(abc)$ is

$$
\frac{(n-1)!}{2\kappa^n}(G_{ijk}+G_{jki}+G_{kij}),\quad
G_{ijk}=\int_\Delta\frac{X^iY^jZ^k}{(1-X)(1-Y)}\,{\rm d}X\,{\rm d}Y.
$$

No degree-zero term occurs in $N^2$.

**4.** Integrating in $Y$ gives $G_{000}=\int_0^1-\log X/(1-X)\,{\rm d}X=\zeta(2)$. The identity $Z=(1-X)+(1-Y)-1$ gives $G_{00k}=2/k^2-G_{00,k-1}$ for $k>0$ by the two one-pole integrals. For $i>0$ write $X=1-(1-X)$ and integrate the canceled term first in $X$ from 0 to $1-Y$. The two beta integrals give

$$
G_{ijk}=G_{i-1,j,k}-\frac{(i-1)!j!k!}{(i+k)n!}.
$$

Interchange $i,j$ when necessary. Each answer is rational plus $(-1)^k\zeta(2)$.

**5.** Use $\int_0^1-\log x/(1+x)\,{\rm d}x=\zeta(2)/2$ by the alternating series. Expanding $1/(1+x)$ instead in $(1-x)/2$ gives $\zeta(2)=2\sum_{n\ge1}H_n/(n2^n)$, where $H_n=\sum_{j=1}^n1/j$. Indeed $\int_0^1-\log x(1-x)^{n-1}{\rm d}x=H_n/n$ by integrating the finite geometric sum. The tail after 96 terms is at most $2/2^{96}$ since $H_n/n\le1$. Combine coefficients of $\zeta(2)$ before taking the upper endpoint with the appropriate sign. Final comparisons use squares and positive rational denominators.

## What the map displays

The disk coordinates $d_1,d_2$ are [the same as for the spring cloud](shape-response.md#two-ways-to-draw-two-arrows). A pixel has no specified scale. Use $a^2=R^2(1+(d_2+\sqrt3 d_1)/2)$, $b^2=R^2(1+(d_2-\sqrt3 d_1)/2)$, $c^2=R^2(1-d_2)$. The determinant for squared lengths gives

$$
{\rm d}\mu=\tfrac1{16}{\rm d}(a^2)\,{\rm d}(b^2)\,{\rm d}(c^2)
=\frac{3\sqrt3}{16}R^5\,{\rm d}R\,{\rm d}d_1\,{\rm d}d_2 .
$$

At $R=1$ set $g=(a+b+c)/2$ and form $X,Y,Z$ as before. Radial integration of each term $x^iy^jz^k e^{-\kappa s}$ gives the coefficient $(n+5)!/\kappa^{n+6}$ multiplying $X^iY^jZ^k$ and the common factor $3\sqrt3/(16g^6)$. The build homogenizes terms to degree 16 with $X+Y+Z=1$ and verifies the total integral and the right-half integral before converting to floating point. The browser precomputes two layers once. Time changes only the multiplier of the interference layer. The two gravity preparations use the same logarithmic color scale. The optional white path is the selected orbit's shape history, with its own clock.

**Try in 3D** takes the selected geometry, chooses a fixed orientation and $R=4$, and applies the [unit rightward push](shape-response.md#sharp-bound-for-a-round-cloud) from rest. This starts a separate Newtonian orbit. The original wave and the time on its player are unchanged. Selecting an unresolved pair encounter leaves the previous orbit intact.

## Reproduce it

```sh
python3 -B scripts/triangle_wave.py
python3 -B scripts/triangle_wave.py --time 2.54
python3 -B scripts/triangle_wave.py --csv > probabilities.csv
python3 -B scripts/design_wave.py --check
python3 -B scripts/test_pair_triangle_wave.py
just proof
```

[Wave.lean](../formal/Wave.lean) proves the kinetic splitting, geometry, interference, event inequality and error arithmetic. [WaveCheck.lean](../formal/WaveCheck.lean) reads the integer coefficients and repeats the finite rational checks as executable guards. The two scripts use different half-space integrations and residual implementations. Neither replaces the analytic proof of the integral reduction and the operator estimates above.

For an independent numerical check run `python3 -B scripts/check_wave_quadrature.py` with NumPy. Its six ordered integration regions and particle-coordinate gradients avoid the pole recurrence and the reduced kinetic operator. The mean energy of $U$ is about $-1.071779315616$, in agreement to the printed precision of [Rebane and Yusupov, Eq. 18](https://www.jetp.ras.ru/cgi-bin/dn/e_075_06_0950.pdf#page=3). The mean for $W$ is about $-0.452886953751$. The residual norms are about $0.000610979360$ and $0.000206110882$. The reference energies used in the sine are rational design choices.

[Related work](three-body-history.md) describes what was known, which numerical checks are independent and what we can claim.
