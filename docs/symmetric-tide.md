# How to subtract two nearly identical pulls

[Full three-body model and fast approximation](gap.md) · [Python implementation](../scripts/gap.py) · [Interactive lab](https://hendler.github.io/threebody/)

A distant star can pull almost equally on a planet and its moon. Their **difference** tells us how the star changes the gap. If we round both pulls before subtracting, that difference can lose almost all its digits. Keep the gap itself as a coordinate. Then the average pull already needed for the motion of the pair also lets us recover the difference.

**Result.** For the exact Newtonian calculation below, equal weighting uniquely minimizes worst-case cancellation among fixed weighted averages. The sharp factor is two, even counting the two contributions to the average separately. This is a bound on one arithmetic operation in the force calculation. The accuracy of an orbit also depends on the inputs, forces, time steps and elapsed time.

## One identity

Let $A,B$ be the pair and $C$ the source. Use the half-gap $p$, the displacement $z$ to the source from the midpoint, and the two arrows to the source,

$$
\begin{aligned}
p&=(B-A)/2,& z&=C-(A+B)/2,\\
u&=z+p=C-A,& v&=z-p=C-B,\\
a&=\|u\|,& b&=\|v\|.
\end{aligned}
$$

Assume distinct positions. Suppress the common multiplier $Gm_C$ and put $F(x)=x/\|x\|^3$. Write $U=F(u)$ and $V=F(v)$. The mean $H=(U+V)/2$ and half-difference $T=(U-V)/2$ contain both pulls. The source contributes $-Gm_C T$ to the acceleration of $p$.

$$
\boxed{\displaystyle
\gamma=4(p\cdot z)\frac{a^2+ab+b^2}{a+b},
\qquad T=\frac{2p-\gamma H}{a^3+b^3}.}
$$

Indeed $4p\cdot z=a^2-b^2$, so $\gamma=a^3-b^3$. Expanding $2p=a^3U-b^3V$ gives $(a^3+b^3)T+\gamma H$. Evaluate $\gamma$ by the dot product to avoid another difference of nearby numbers. The identity is exact for any shape, including collinear triples. The [degree-five shortcut](gap.md) for nearly equal source distances has its own approximation error.

## What the factor measures

Consider any fixed $0\le\lambda\le1$. Set

$$
H_\lambda=\lambda U+(1-\lambda)V,\quad
L_\lambda=(1-\lambda)a^3+\lambda b^3,\qquad
T=\frac{2p-\gamma H_\lambda}{2L_\lambda}.
$$

The last equality follows by expansion. Write $c=2\|p\|$. Two natural measures of cancellation are

$$
R_\lambda=\frac{c+|\gamma|\|H_\lambda\|}{2L_\lambda\|T\|}
\ \le\
R_\lambda^+=\frac{c+|\gamma|(\lambda a^{-2}+(1-\lambda)b^{-2})}{2L_\lambda\|T\|}.
$$

If each numerator vector has a norm error at most $\epsilon$ times its own length, the relative output error is at most $R_\lambda\epsilon$ with exact division. The stronger $R_\lambda^+$ allows independent errors on all three summands $2p,-\gamma\lambda U,-\gamma(1-\lambda)V$. Both ratios have a positive denominator because the inverse-square vector field is injective off the source.

In comparison, direct subtraction has factor $(a^{-2}+b^{-2})/(2\|T\|)$. Take $a=b=1$ and shrink $c$. The direct factor is $2/c$, while the displayed identity gives $T=p$ and factor one.

## Sharp bound for the symmetric choice

**Theorem.** For $\lambda=1/2$ and $a\ne b$,

$$
R_{1/2}\le R_{1/2}^+\le
1+\frac{4a^2b^2}{(a+b)(a^3+b^3)}<2.
$$

Equality in both weak inequalities holds for arrows on the same ray. At equal lengths both factors are one. Thus the supremum over distinct positions is two.

**Proof.** Let $h=|a-b|$, so $h\le c\le a+b$. Expanding $4\|T\|^2$ using $2u\cdot v=a^2+b^2-c^2$ gives

$$
4\|T\|^2=\frac{c^2+Q}{(ab)^3},\qquad
Q=\frac{h^2(a^2+ab+b^2)}{ab}.
$$

For $h>0$ put $P=|\gamma|(a^{-2}+b^{-2})/2$. Holding $a,b$ fixed,

$$
R_{1/2}^+=\frac{2(ab)^{3/2}}{a^3+b^3}\frac{c+P}{\sqrt{c^2+Q}},
\qquad \frac QP=\frac{2ab}{a^2+b^2}h\le h.
$$

The last fraction depending on $c$ is largest at $c=h$. Its derivative has the sign of $Q-Pc\le0$. Equivalently, without differentiation,

$$
\begin{aligned}
&(h+P)^2(c^2+Q)-(c+P)^2(h^2+Q)\\
&\quad=(c-h)\big[(h+P)(Pc-Q)+(c+P)(Ph-Q)\big]\ge0.
\end{aligned}
$$

At $c=h$ the arrows are parallel with the same direction and $2\|T\|=|a^{-2}-b^{-2}|$. Substitution gives the stated bound. It is strictly below two because $(a+b)(a^3+b^3)-4a^2b^2=(a-b)^2(a^2+3ab+b^2)$. Let the two lengths tend to equality on the same ray to approach two. If the lengths agree exactly then $\gamma=0$, giving factor one immediately.

## Why the average must have equal weights

Take $u$ and $v$ on the same ray with $t=a/b\ne1$. The two factors coincide and reduce to

$$
R_\lambda=R_\lambda^+=1+
\frac{2t^2}{(1+t)((1-\lambda)t^3+\lambda)}.
$$

The continuous extension of this expression to $t=1$ equals two and its derivative there is $3(\lambda-1/2)$. For any unequal weights it therefore exceeds two on one side of equality, arbitrarily close to $t=1$. Such examples even have $AB$ strictly shortest. This proves the unique minimax claim for both factors.

**An important qualification.** A weight chosen from the geometry can do as well in the worst case. When $a\ge b$, the derivative of $R_\lambda^+$ with respect to $\lambda$ equals

$$
\frac{\gamma(c+a-b)}{2L_\lambda^2\|T\|}\ge0 .
$$

Thus using only $V$ here, and only $U$ when $b>a$, minimizes the expanded factor separately at each geometry. The symmetric rule uses a single expression with no choice of endpoint. This theorem makes no claim of superiority over every adaptive method.

## From algebra to computation

The dot product can itself be small. Suppose its absolute error is at most $\epsilon\|p\|\|z\|$ with all other quantities exact. Its contribution to relative error in the symmetric formula is at most $3\epsilon$. To see this, the expression for $4\|T\|^2$ shows that $2\|T\|/c$ is smallest at $c=a+b$, when the arrows point opposite ways. Thus

$$
\frac{\|T\|}{\|p\|}\ge\frac{a^{-2}+b^{-2}}{a+b}.
$$

Using $\|H\|\le (a^{-2}+b^{-2})/2$ and $2\|z\|\le a+b$ gives

$$
\frac{\|\delta T\|}{\|T\|}
\le \epsilon\frac{(a+b)(a^2+ab+b^2)}{a^3+b^3}
\le 3\epsilon.
$$

These are separate perturbation bounds. They do not include rounding in every intermediate quantity, changes in initial data, overflow, close encounters or propagation of errors in time. If the input coordinates have already lost the gap, a different force formula cannot restore it.

For a tight pair the mean is safe to form directly. In fact $\|H\|^2-\|T\|^2=(\|z\|^2-\|p\|^2)/(ab)^3$. When $\|z\|\ge\|p\|$ the direct mean has cancellation factor at most $\sqrt2$ by the parallelogram law. This includes every case where $AB$ is the shortest side. An optional dual rule for other geometries follows by swapping $p,z$, which changes $v$ to $-v$ and interchanges $H,T$. One can then form $T$ directly and use $H=(2z-\gamma T)/(a^3+b^3)$, with the same bounds when $H\ne0$.

## Earlier work and what to check

- Storing small relative vectors is standard in chain regularization. See [Mikkola and Merritt, §4.2](https://arxiv.org/pdf/0709.3367#page=4) and [Rantala et al., §2.2](https://arxiv.org/pdf/2001.03180#page=3).
- The symmetric identity is an application of the discrete product rule. See [LeMesurier, equation (25)](https://doi.org/10.1103/PhysRevE.88.032707), applied here to position as distance cubed times field.
- Encke and Battin methods already avoid near-equal force subtraction. [Hernández and Holman, equations (4)–(9)](https://arxiv.org/pdf/2010.13907#page=2) use a one-sided formula. For $q=4p\cdot z/b^2$, their coefficient $1-(1+q)^{-3/2}=\gamma/a^3$ corresponds to $\lambda=1$. [Bartram and Wittig](https://arxiv.org/pdf/2102.00465#page=7) give a related implementation. [Flores et al., Appendix A](https://arxiv.org/pdf/2510.12227#page=37) discuss cancellation in the solar and lunar tide on a satellite.

The candidate contribution is the sharp cancellation bound and unique optimum **among fixed blends**, together with the distinction between fixed and adaptive choices. A targeted search of web and arXiv sources on differential acceleration, tidal forces, Encke and Battin formulations, chain coordinates and symmetric product rules did not identify this exact theorem. Historical priority and independent review remain open.
