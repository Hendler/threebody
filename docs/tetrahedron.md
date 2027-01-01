# How long can a tetrahedron hide its spin?

[Two possible motions](pair-motion.md) · [Cartesian checks](../scripts/test_pair_tetrahedron.py) · [Review question](https://github.com/Hendler/threebody/issues/3)

**Six derivatives can all agree and still predict different distances.** For a triangle, five suffice. With four bodies even a mirror-symmetric start can keep the difference hidden until derivative seven.

Consider four labelled Newtonian point masses, positive and known, initially noncoplanar in three dimensions. Use $G=1$ and no extra forces. Compare two solutions whose six squared distances and first two derivatives agree at zero. The [snapshot theorem](pair-motion.md) gives at most two candidate states up to rigid frame changes and common drift.

- In the family below, **seven is sharp**. Every first difference from order three through seven occurs.
- For arbitrary such tetrahedra, a first difference must occur **by order 683** if it occurs at all. This loose upper bound proves finiteness. The sharp general cutoff remains open.
- In practice, test a simple matrix condition on **one** orbit, starting at order zero. The high bound is a theoretical guarantee for exact data. Estimating hundreds of derivatives from noisy observations would be unreliable.

These are proposed written results. The numerical checks cover explicit examples. Historical priority, peer review and formal verification are outstanding.

## A seventh derivative you can compute by hand

Set all masses to one and start at

$$
A=(0,0,u),\quad B=(0,0,-u),\quad
C=(-1/2,y,0),\quad D=(1/2,y,0),\qquad u,y>0.
$$

Give each point $(X,Y,Z)$ velocity $(\gamma X-\sigma\omega Y,\gamma Y+\sigma\omega X,dZ)$ with $\omega>0$ and $\sigma=\pm1$. The two signs have identical initial distance rates and relative speed norms. Thus all six squared distances also have identical second derivatives.

Choose $u=2/3$, $y=\sqrt{11}/6$, $\omega^2=37/32$ and $\gamma=d=0$. The edge $AB$ has length $4/3$ and all five other lengths are one. The first gap (positive spin minus negative) is

$$
\Delta(AC^2)^{(7)}(0)=-24u^2 y\,\omega^3(\omega^2-4)\ne0.
$$

The full rule for this family is given below. Read down to the first true condition, with $h_0=(2u)^{-3}$.

| Condition | First difference | First nonzero derivative of $g-f$ |
|:--|--:|--:|
| $u^2+y^2+1/4\ne1$ | 3 | $1-(u^2+y^2+1/4)^{-3/2}$ |
| $\gamma\ne d$ | 4 | $-3u^2(\gamma-d)$ |
| $\omega^2\ne2(1-h_0)$ | 5 | $-3u^2(\omega^2-2(1-h_0))$ |
| $\gamma\ne0$ | 6 | $3u^2\omega^2\gamma$ |
| Otherwise | 7 | $3u^2\omega^2(\omega^2-4)$ |

### Proof of the table

Let $O=(A+B)/2$, $U=(C+D)/2-O$, $V=(D-C)/2$ and $W=(A-B)/2$. Reflection across the horizontal plane swaps A and B and preserves the data, so $W$ stays vertical and $U,V$ horizontal. Write

$$
P=U\cdot V,\quad K=U\cdot V'-U'\cdot V,\quad
f=\tfrac12(AC^{-3}+AD^{-3}),\quad g=CD^{-3},\quad h=AB^{-3}.
$$

Here $AC,AD$ denote lengths. Since $AD^2-AC^2=4P$, their inverse cubes differ by an analytic multiple of $P$. Summing the pair forces gives

$$
U''=-4fU+O(P)V,\qquad V''=-2(f+g)V+O(P)U,\qquad W''=-2(h+f)W.
$$

Differentiating $P$ three times gives $P'''=2(g-f)K+O(P,P')$, with analytic coefficients multiplying $P,P'$. Initially $P=P'=P''=0$ and $K=\sigma\omega y$. If $j$ is the first nonzero order of $g-f$, induction gives $P^{(j+3)}(0)=2(g-f)^{(j)}(0)K(0)$ with all lower orders zero. Reflection across $X=0$ swaps C and D and reverses the spin. Hence only the four cross edges can differ, and

$$
\Delta(AC^2)^{(j+3)}(0)=-8\omega y\,(g-f)^{(j)}(0).
$$

To compute successive orders $j\ge1$, suppose $g-f$ vanishes through order $j-1$. Then $U,V$ solve the same scalar acceleration law with coefficient $-4f$ through that order. Through order $j+1$ they undergo a common rotation and scaling $R$ because their initial velocities have that form. Let $W=S W(0)$. The radial equations, using conserved angular momentum for the common scalar law, are

$$
R''=\omega^2/R^3-4fR,\qquad S''=-2(h+f)S,\qquad
R(0)=S(0)=1,\quad R'(0)=\gamma,\quad S'(0)=d .
$$

Thus through order $j$, $g=R^{-3}$ and $f=((1-u^2)R^2+u^2 S^2)^{-3/2}$. The first unequal derivative of $R,S$ gives $(g-f)^{(j)}=-3u^2(R-S)^{(j)}$ at zero. Their second derivative difference is $\omega^2-2(1-h_0)$. Once this cancels, substituting $S=R$ through order $j-2$ and $h=h_0 S^{-3}$ gives

$$
R''-S''=\omega^2(R^{-3}-R^{-2})
$$

through that order. The next difference is $-\omega^2\gamma$. If this also vanishes the fourth difference is $-\omega^2(\omega^2-4)$, nonzero since $0<\omega^2=2(1-h_0)<2$. This proves each row.

## A test for any number of bodies

The following form of [Lagrange's reduction](https://arxiv.org/abs/1111.1334) keeps track of which force coefficients break a tie. Work in the center-of-mass frame. Let $Q$ have columns $\sqrt{m_i}(x_i-x_{\rm cm})$ and put $M=\sum_i m_i$, $e_i=\sqrt{m_i/M}$. On the label space $E=e^\perp$, define

$$
S=Q^\top Q,\qquad T=Q^\top Q'-Q'^\top Q,\qquad Q''=QA,
$$
$$
f_{ij}=\|x_i-x_j\|^{-3},\quad A_{ij}=\sqrt{m_i m_j} f_{ij}\ (i\ne j),\qquad
A_{ii}=-\sum_{j\ne i}m_j f_{ij}.
$$

The symmetric matrix $A$ annihilates $e$ and is negative definite on $E$ by its pairwise difference quadratic form. The squared distances determine $S$ linearly by centering, and conversely. Using $[A,B]=AB-BA$ and $\{A,B\}=AB+BA$, differentiation gives

$$
S'''=\{S,A'\}+2\{S',A\}+[A,T],\qquad T'=[S,A].
$$

Let $D=\Delta T(0)$ and follow either solution. Find the least $k\ge0$ with $[A^{(k)}(0),D]\ne0$. Then

$$
\boxed{\Delta S^{(k+3)}(0)=[A^{(k)}(0),D]}
$$

and every earlier derivative agrees. Indeed, if $S$ agrees through order $k+2$, so does $A$ because it depends only on $S$. Derivatives of $T$ of positive orders through $k$ agree by the second equation. Differentiate the first equation $k$ times and subtract to obtain the formula. Starting with the common snapshot proves the assertion by induction. If all commutators vanish, both analytic histories coincide throughout the common collision-free interval.

## Why a finite order suffices for a tetrahedron

Assume $D\ne0$, as $D=0$ settles every order. We show that commutation through $K=680$ forces identical histories. This part uses $\dim E=3$ and invertibility of $Q(0):E\to\mathbb R^3$.

### 1. Only one shape parameter survives

The skew map $D$ rotates a plane and has kernel spanned by a unit vector $b\in E$. Symmetric maps commuting with it are scalar on that plane and preserve the kernel. Hence through order $K$,

$$
A=-\lambda (I-ee^\top)+\eta bb^\top,\qquad
f_{ij}=\frac{\lambda}{M}(1+\rho q_iq_j),\qquad
q_i=\frac{b_i}{\sqrt{m_i}},\qquad \rho=\frac{M\eta}{\lambda}.
$$

Choose analytic $\lambda,\eta$ by projecting $A$ onto this two-dimensional space. All equalities through order $K$ allow an error $O(t^{K+1})$. We have $\lambda(0)>0$, $\eta(0)<\lambda(0)$ and $\sum_i m_i q_i=0$.

By the [spanning case](pair-motion.md#when-is-the-missing-bit-needed), in physical space the two horizontal velocities are a common expansion plus opposite rotations, with arbitrary common vertical velocity. The vertical axis is along $Q(0)b$ since $D$ is proportional to $Q(0)^\top JQ(0)$ for a quarter turn $J$ in the horizontal plane, zero on its normal. Write $Y$ for the horizontal rows of $Q$ and $z^\top$ for the vertical row. Then $Y(0)b=Y'(0)b=0$. The equation for $Yb$ is homogeneous through order $K$, so $Yb=O(t^{K+3})$. Thus through order $K$,

$$
Y''=-\lambda Y,\qquad z''=-\lambda z+\eta (b^\top z)b .
$$

As in the example, the horizontal motion is a common rotation and scaling $R$ through order $K+2$, with $R(0)=1$ and $R''=\omega^2/R^3-\lambda R$ for initial spin magnitude $\omega>0$. Write $H_0=Y(0)^\top Y(0)$. Since $b^\top z(0)\ne0$, removing the vertical contribution gives

$$
H(S):=S-\frac{Sbb^\top S}{b^\top S b}=R^2 H_0+O(t^{K+3}).
$$

**The shape parameter changes by order four.** Otherwise $\rho=\rho(0)+O(t^5)$ implies $S=\ell^2 S(0)+O(t^5)$ for $\ell=(\lambda(0)/\lambda)^{1/3}$. Applying $H$ gives $\ell=R+O(t^5)$, hence $z=Rz(0)+O(t^5)$ by comparing the vertical outer products. Subtract the two acceleration laws to get

$$
\omega^2 z(0)=\eta R^4(b^\top z(0))b+O(t^3).
$$

Consequently $z(0)$ is parallel to $b$ and $\eta R^4=\omega^2+O(t^3)$. Yet $\eta=\eta(0)R^{-3}+O(t^5)$, so $R=1+O(t^3)$. This contradicts $R''(0)=\eta(0)-\lambda(0)<0$.

### 2. A bound on the order of a zero

Group the six edges by their distinct products $p_a=q_iq_j$. There are $2\le m\le6$ classes since the $q_i$ have both signs. Let $B_a$ be the centered Gram matrix obtained by assigning squared distance one to class $a$ and zero to all other edges. This is a linear operation even for unrealizable distances. The $B_a$ are independent by invertibility of centering on the space of hollow distance matrices. Put

$$
G(v)=\sum_{a=1}^m B_a(1+p_av)^{-2/3},\qquad
P(B)=(b^\top B b)B-Bbb^\top B.
$$

We have $S=(\lambda/M)^{-2/3}G(\rho)+O(t^{K+1})$. For any linear functional $L$ on symmetric matrices with $L(H_0)=0$, the scalar $F(v)=L(P(G(v)))$ therefore satisfies $F(\rho(t))=O(t^{K+1})$.

**Lemma.** The $n=m(m+1)/2$ products $(1+p_a v)^{-2/3}(1+p_c v)^{-2/3}$, $a\le c$, are linearly independent. At any point where all factors are positive, a nonzero linear combination has order of vanishing at most 170.

**Proof.** A local substitution $v=u/(1+cu)$ shifts every $p_a$ by $c$ and multiplies all products by a common nonzero analytic factor. Choose $c$ sufficiently small so the new parameters are all nonzero. Continue around each of the $m$ distinct roots in the complex plane. Each loop multiplies just one basic factor by a primitive cube root of unity. Products have distinct vectors of multiplicities modulo three, so averaging a putative relation over all loops with the inverse phase of a chosen product isolates that term. This proves independence.

Denote the products after this change by $h_j$ and form the normalized Wronskian

$$
W=\frac{\det(h_j^{(r)})_{0\le r<n,\;1\le j\le n}}{\prod_j h_j}.
$$

It is rational since each $h_j'/h_j$ is rational. It is nonzero as a function. Indeed constant column operations on independent analytic germs at a regular point give distinct leading orders, and the leading determinant of their falling factorials is a nonzero Vandermonde determinant.

At a root, $n-m$ products are regular, $m-1$ have exponent $-2/3$, and one has exponent $-4/3$. Within each group of size $s$, constant column operations on the numerator give analytic multipliers with orders at least $0,1,\dots,s-1$ after factoring off the common power. Differentiation of order $r$ loses at most $r$ powers. The denominator cancels the original fractional powers. Hence the pole order is at most

$$
\binom n2-\binom{n-m}2-\binom{m-1}2=m(n-m)+m-1.
$$

At infinity all columns share $u^{-4/3}$ times analytic multipliers in $1/u$. The same elimination gains at least $\binom n2$ powers of $1/u$, and differentiation gains at least another $\binom n2$. Thus $W$ vanishes at infinity to order at least $n(n-1)$. The total number of finite zeros with multiplicities is bounded by

$$
m[m(n-m)+m-1]-n(n-1)\le150 .
$$

At a regular point, replace one numerator column by a nonzero linear combination of order $l$, choosing a column with nonzero coefficient. This multiplies $W$ by a nonzero constant. The new column vanishes through at least order $l-(n-1)-1$, so $l\le150+n-1\le170$, proving the lemma.

Since $\rho(t)-\rho(0)$ first changes at order at most four, a nonzero $F$ would have order at most $4\cdot170=680$ after substitution. Thus all such $F$ vanish identically. Independence of the products now says each quadratic coefficient vanishes separately. Equivalently, **every** $B$ in the span of the $B_a$ has $P(B)$ proportional to $H_0$.

### 3. The remaining shapes preserve the tie forever

That span contains the positive definite $S(0)$. Change basis by congruence so that $S(0)=I$ and $b$ lies along the third coordinate (rescale $b$ to unit length). The formula for $P$ transforms by the same congruence up to a common scalar, with $b$ transformed as a vector. Then the upper block of $P(I+tB)$ must be scalar for every $t$. It equals

$$
(1+tB_{33})(I_2+tB_{hh})-t^2 B_{h3}B_{h3}^\top.
$$

The linear term makes $B_{hh}$ scalar, and the quadratic term forces the rank-at-most-one outer product to vanish. Thus $m=2$ and in the original coordinates the span is precisely that of $H_0$ and $z(0)z(0)^\top$. In particular $S'(0)$ lies in it, so $z'(0)$ is parallel to $z(0)$ by differentiating $S=Y^\top Y+zz^\top$.

We also need $z(0)$ parallel to $b$ in the **original** Euclidean metric on $E$. Put $B_*=\sum B_a$, corresponding to six unit edges. On $E$, $B_*$ is the restriction as a quadratic form of $\operatorname{diag}(m_i)/2$ by centering. Thus $B_* b$ is a nonzero multiple of $z(0)$, and its outer product lies in the span. Its squared distances, evaluated on the edge vectors with entries $1/\sqrt{m_i},-1/\sqrt{m_j}$, are $(m_iq_i-m_jq_j)^2/4$. They must be constant within each product class.

With just two products and both signs, the possibilities up to reordering are as follows. A zero forces exactly two nonzero entries. Without zeros, positive and negative products must each be constant, forcing common values within each sign group.

- $(a,c,0,0)$ is impossible. A zero paired with zero has zero vertical difference, whereas a zero paired with $a$ does not.
- $(a,a,a,c)$ forces the first three masses equal. Three real numbers with all pairwise gaps equal coincide.
- $(a,a,-a,-a)$ forces masses equal within each sign group since the cross-group mass sums must agree.

In both remaining cases $m_iq_i$ is affine in $q_i$. Projecting away $e$ then gives $B_* b$ parallel to $b$, as required.

Finally the exact motions with $Y=R\,\mathrm{Rot}(\theta)Y(0)$ and $z=s b$ preserve the equations. Their Gram matrices remain in the two-dimensional span, so the inverse cubes remain constant within each class. Any two class values are affine in the two products. Thus $A$ retains the required form, and the equations reduce exactly to $R''=\omega^2/R^3-\lambda R$, $s''=(\eta-\lambda)s$, $\theta'=\pm\omega/R^2$. The scalar equations for $R,s$ and their initial data agree for both signs. Uniqueness gives identical distances locally, and analyticity extends the identity throughout the common regular interval. This proves the bound.

## Check the examples

Run `python3 -B -m unittest discover -s scripts -p 'test_pair_tetrahedron.py' -v`. The tests differentiate the Cartesian forces by power series, checking all six edges independently of the symmetry reduction. They also check an equilateral base with an axial fourth body where the two spins stay indistinguishable.
