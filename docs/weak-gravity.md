# Does a little gravity favor an inward push?

For the [three-dimensional Gaussian wave](focus.md) maximize the probability of $AC<BC$ with a quadratic phase, allowing the measurement time to change. Use $H_g=-\Delta/2-gV$, $V=1/AB+1/AC+1/BC$ as in the [gravity bounds](focus-gravity.md). This treats Newtonian pair attraction in quantum mechanics.

**The label symmetry survives exactly.** Swapping A and B commutes with $H_g$ and complements the event, at every coupling. Thus the best push for the opposite event is the reflected push. Optimizing phase and observation time together in free flight, $+kJ$ at $t=1/\sqrt{1+k^2}$ maximizes this event and $-kJ$ minimizes it. They are not competing maxima. Gravity can still change the best phase.

**First-order prediction.** At $k=1$ our numerical evaluation suggests a small inward dilation, a change in the relative focusing of the two arrows, and an earlier observation. The optimized success probability itself falls initially. The table gives coefficients of $g$, with the zeroth-order quantities defined below.

| $k$ | probability | dilation | relative focusing | inverse time |
|---|---:|---:|---:|---:|
| 0.5 | −0.014515 | −0.003238 | 0.007874 | 0.240645 |
| 1 | −0.014263 | −0.014363 | 0.021548 | 0.294441 |
| 2 | −0.006088 | −0.060136 | 0.026581 | 0.394186 |

The formulas below are analytic. The signs and decimals in this table are **numerical**, without certified error bounds. Run `python3 -B scripts/focus_perturbation.py` to compare three quadrature orders. This answers the small-coupling question in [issue 3](https://github.com/Hendler/threebody/issues/3) on a fixed finite time interval. It does not justify extrapolation to $g=1$ or times diverging as $g\to0$.

## The first variation of every optimizer

Fix $k>0$, $w=\sqrt{1+k^2}$ and $0\le t\le T$ with $T>1/w$ fixed. Use all real symmetric $6\times6$ matrices $S$ with $\|S\|_F^2\le6k^2$. Write $J(X,Y)=(Y,X)$ and $K(X,Y)=(X,-Y)$. To compute three scalar derivatives use

$$
S=aI+uJ+vK,\quad u=\sqrt{k^2-a^2-v^2},\qquad \lambda=1/t=w+b-a.
$$

Let $G(a,v,b)$ be the coefficient of $g$ in the event probability for this choice. All subscripts below denote derivatives at $a=v=b=0$. For $g\downarrow0$ **every maximizing pair** has

$$
\begin{aligned}
S_* &= kJ + g\frac{k}{F'(k)}(G_a I+G_v K)+o(g),\\
1/t_* &= w + \frac{g}{F'(k)}(G_b/k-kG_a)+o(g),\\
P_* &= F(k)+gG(0,0,0)+o(g),\\
F(k)&=\tfrac12+(\arctan k+k/w^2)/\pi,\qquad F'(k)=2/(\pi w^4).
\end{aligned}
$$

This statement does not assume uniqueness away from zero.

### Why three derivatives suffice for 21 coefficients

The free optimum is unique by the [finite-time theorem](focus.md). Free probability is smooth near it by Gaussian integration. The outward radial derivative there is $F'(k)>0$, since the time derivative vanishes. On the budget sphere the free Hessian including time is strictly negative, as follows.

For the displayed three directions the correlation of the two observed triples is

$$
r=\frac{2u(w+b)}{\sqrt{((w+b)^2+1+u^2+v^2)^2-4v^2(w+b)^2}}.
$$

The probability is $F(r/\sqrt{1-r^2})$ by the Gaussian cone formula below. Its Taylor polynomial through degree two is

$$
F(k)-\tfrac12 F'(k)[(a^2+v^2)/k+kb^2].
$$

Use the two eigenspaces of $J$. A tangent matrix has diagonal blocks $aI+P,aI+Q$ with $P,Q$ traceless symmetric, plus arbitrary off-diagonal block $R$. Free probability is invariant under independent orthogonal changes of the two bases. Averaging each traceless block gives zero, and flipping one basis changes only the sign of $R$. Thus there are no mixed Hessian terms with these blocks. Independent sign flips and permutations force the quadratic form in $R$ to be a multiple of $\|R\|_F^2$, determined by $R=vI$ above.

For $P$ or $Q$ alone put $D=w\pm k$, $B=P$ or $Q$, and let $U$ be uniform on the unit sphere in three dimensions. Before adjusting the budget, the log of the conditional ratio of upper to lower Gaussian scales changes by

$$
\pm\left[\epsilon\frac{U^\top B U}{2w}
+\epsilon^2\left(\frac{U^\top B^2 U}{4wD}
-\frac{(U^\top B U)^2}{4w^2}\right)\right]+O(\epsilon^3).
$$

Indeed each squared scale matrix is $(D I+\epsilon B)^2+I$ up to a common factor, and $D^2+1=2wD$. The success function of the log ratio $L$ is $F(\sinh L)$ by the ratio of two independent chi radii. At $\sinh L=k$ it has derivative $wF'(k)$ and negative second derivative. For the upper block the probability gain at order two is at most $F'(k)\|P\|_F^2/(12D)$ by averaging. For the lower block it is nonpositive since $(U^\top Q U)^2\le U^\top Q^2 U$ and $D<w$. Restoring the budget subtracts $F'(k)\|B\|_F^2/(12k)$ in either case, by changing the $J$ coefficient to $\sqrt{k^2-\epsilon^2\|B\|_F^2/6}$. This proves strict negativity.

For the perturbed problem let $\Pi$ be the event projector, $\psi$ the launched state, $U_g(t)=\exp(-itH_g)$ and $\Pi(t)=U_0(-t)\Pi U_0(t)$. Duhamel's identity, with the inner product linear in its second argument, gives

$$
G=-2\int_0^t\operatorname{Im}\langle\psi,\Pi(t)U_0(-s)V U_0(s)\psi\rangle\,ds.
$$

The expansion through first order with $o(g)$ remainder is uniform also for the first derivatives in phase and time. Indeed $V:H^2\to L^2$ is bounded by the [pair Hardy estimate](triangle-wave.md#the-operator-and-the-domain). In the Duhamel integral replace $U_g$ by $U_0$ with $o(1)$ error by uniform strong convergence on bounded times and compact sets of vectors. This convergence follows first on $H^2$ by the same identity and then by density. The launched states and their phase derivatives form compact families of Schwartz functions. For the time derivative apply the expansion to $U_g(t)H_0\psi$ and use strong convergence on $U_g(t)V\psi$ in $\partial_t U_g(t)\psi=-iU_g(t)(H_0\psi-gV\psi)$.

By compactness all maxima converge to the free one and lie on the budget sphere for small $g$. In local coordinates the zero gradient equation is $0=Hh+g\nabla G+o(|h|+g)$, with $H$ the invertible free Hessian. Hence $h=-gH^{-1}\nabla G+o(g)$. Simultaneous spatial rotations preserve gravity, the state at the free optimum and the event. The invariant tangent directions are precisely $a,v,b$ since a three-by-three block commuting with all rotations is scalar. Both the gradient and its image under the inverse Hessian are invariant. The Taylor polynomial now gives the claimed shifts.

## Two scalar integrals instead of a six-dimensional grid

Work with two-by-two blocks, suppressing the common spatial identity. Put $M=\lambda I+S$, $N=I+sS$. For each pair column $d=(\sqrt2,0)^\top,(1/\sqrt2,\pm\sqrt{3/2})^\top$ use

$$
C=(M^2+I)/2,\quad D=d^\top(N^2+s^2I)d/2,\quad
B=[MN+sI+i(\lambda s-1)I]d/2.
$$

These are the ordered covariances of the scaled final coordinate $Z=Mz_0+p_0$ and earlier pair vector $R=d^\top(Nz_0+s p_0)$ in the unphased Gaussian. The event is unchanged by scaling by $\lambda>0$. In particular $\langle ZR^\top\rangle=B$ in one spatial component since $\langle z_0p_0^\top\rangle=iI/2$. Retaining this imaginary part matters. For $0\le y<1$ define

$$
A=C-y^2BB^\top/D,\qquad
q=A_{12}/\sqrt{\det A},\qquad
H(A)=\tfrac12+[\arctan q+q/(1+q^2)]/\pi .
$$

Then

$$
G=-2\sqrt{2/\pi}\sum_d\int_0^t\frac{ds}{\sqrt D}
\int_0^1\operatorname{Im} H(A)\,dy .
$$

To verify this, insert $1/|R|=(2/\sqrt\pi)\int_0^\infty e^{-l^2|R|^2}\,dl$ in the ordered expectation. The integral converges even in state norm by the Gaussian radial law (the norm decays as $l^{-3/2}$). The characteristic function of $Z$ followed by that of $R$ is the Gaussian with the displayed ordered covariance, by the scalar commutator formula for exponentials. Fourier integration of the second exponential against the Gaussian weight gives mass $(1+2Dl^2)^{-3/2}$ and covariance $A$ at $y=\sqrt{2D}l/\sqrt{1+2Dl^2}$. This substitution cancels the mass factor. The transpose in $BB^\top$ has no conjugation.

For real positive definite $A$, standardize each triple then take their sum and difference. Independent chi radii give the cone probability $H(A)$ by integrating a $\mathrm{Beta}(3/2,3/2)$ variable. For the complex case $\operatorname{Re}A>0$ by the real covariance inequality and $y<1$. The Gaussian integral continues analytically on this domain. The principal square root is valid because the two eigenvalues have positive real parts. The arctangent cuts cannot occur since $A_{12}^2/(A_{11}A_{22})$ cannot be real and at least one. Otherwise $|\operatorname{Re} A_{12}|\ge\sqrt{\operatorname{Re} A_{11}\operatorname{Re} A_{22}}$. This proves the formula by continuation.

**Independent check on the dilation coefficient.** In the formula at zero parameters, weighting the integrand by $s$ gives $G_a$. Indeed the [free conformal change of variables](https://terrytao.wordpress.com/2013/02/14/the-pseudoconformal-and-conformal-transformations/) for adding $aI$ sends $z$ to $z/(1+at)$ and $t$ to $\sigma=t/(1+at)$. Direct substitution of the factor $(1+at)^{-3}\exp(ia|z|^2/[2(1+at)])$ in the equation changes $g$ to $g/(1-a\sigma)$ by degree $-1$ homogeneity. The cone is invariant, the reduced final time is fixed at fixed $b$, and $u_a=0$ at zero. Differentiating the first-order integral gives the time weight. [Tests](../scripts/test_pair_perturbation.py) compare this with varying $a$ directly.
