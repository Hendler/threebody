# One push wins at every margin

[Interactive experiment](https://hendler.github.io/threebody/#response) · [Gravity bounds](focus-gravity.md) · [Python](../scripts/focus.py) · [Shape coordinates and initial rate](shape-response.md) · [Prior work](three-body-history.md)

Suppose three labelled particles start in a round cloud. We want C to end up closer to A than to B. We have a fixed amount of energy for one push and can choose when to look. **How often can we succeed?**

For three equal pair springs, or for free flight, one push answers a whole family of questions. It maximizes the chance that C is closer to A. It also maximizes the chance that A wins by any specified margin, measured relative to the triangle's size. The same observation time works for every margin.

For the Gaussian quantum state below, a push that adds as much kinetic energy as the state initially has raises the best possible chance from $50\%$ to

$$
\frac34+\frac{1}{2\pi}\simeq 90.9155\%.
$$

The limit depends on the initial cloud, the type of push and the subsequent forces. It does not limit the predictability of an individual orbit.

## The experiment

Use labelled unit masses in three spatial dimensions. Remove the center of mass and write

$$
X=\frac{A-B}{\sqrt 2},\qquad Y=\frac{2C-A-B}{\sqrt 6},\qquad
z=(X,Y),\qquad J(X,Y)=(Y,X).
$$

The horizontal coordinate of the [shape disk](shape-response.md#two-ways-to-draw-two-arrows) is

$$
x=\frac{z^\top Jz}{|z|^2}
=\frac{2X\cdot Y}{|X|^2+|Y|^2}
=\frac{\sqrt3\,(BC^2-AC^2)}{BC^2+AC^2+AB^2}.
$$

Here $BC$ means the distance from B to C. Positive $x$ means $AC<BC$. The score runs from $-1$ to $1$. We call $x>\tau$ a win at margin $\tau$.

Take independent centered Gaussian vectors $z_0,\xi$ with covariance $I_6/2$. Give the particles a linear push $S z_0$ on top of their initial random momentum $\nu\xi$ with $\nu>0$. For $k\ge0$ the post-push momentum and budget are

$$
p_0=S z_0+\nu\xi,\qquad
\frac{\mathbb E|S z_0|^2}{\mathbb E|z_0|^2}
=\frac{\|S\|_F^2}{6}\le k^2.
$$

The Frobenius norm squared is the sum of all squared entries. The budget allows at most $3k^2/2$ extra mean kinetic energy. Classically $S$ can be any real $6\times6$ matrix. A quadratic position impulse gives a symmetric $S$.

We require that all six coordinates propagate with the same two scalar coefficients,

$$
z(t)=\alpha z_0+\beta p_0,\qquad (\alpha,\beta)\ne(0,0).
$$

| Motion after the push | $\alpha$ | $\beta$ |
| --- | --- | --- |
| Equal pair springs, $V=(BC^2+AC^2+AB^2)/6=\lVert z\rVert^2/2$ | $\cos t$ | $\sin t$ |
| Free flight | $1$ | $t$ |

The same argument works for a time-dependent common oscillator frequency. The bound applies at every time. Attaining it requires an accessible ratio $\alpha/\beta$ as specified below.

**Quantum interpretation.** In units $\hbar=1$, start with $\psi_0(z)=\pi^{-3/2}\exp(-|z|^2/2)$ and apply $\exp(i z^\top S z/2)$ with symmetric $S$. The post-push Wigner function is proportional to $\exp(-|z|^2-|p-Sz|^2)$. Under either Hamiltonian in the table, [quadratic Wigner evolution](https://arxiv.org/abs/quant-ph/0304087) gives the position law above with $\nu=1$. This provides the distribution of a position measurement at a chosen time. It makes no assumption about repeated measurements of the same particles.

## Sharp result

Set

$$
\lambda_*=\sqrt{k^2+\nu^2},\qquad B_*=\frac{k}{\lambda_*},\qquad
H(r)=\frac12+\frac{\arcsin r+r\sqrt{1-r^2}}{\pi}.
$$

For every allowed matrix, every observation time and every $-1<\tau<1$,

$$
\boxed{\Pr\{x(t)>\tau\}\le
H\left(\frac{B_*-\tau}{1-B_*\tau}\right).}
$$

For $k>0$ equality at **any one** such margin holds exactly when

$$
\boxed{\beta\ne 0,\quad \alpha/\beta=\pm\lambda_*,\quad S=\pm kJ}
$$

with matching signs. Thus the same choice attains equality at **all** margins. In particular it maximizes the expectation of every bounded nondecreasing function of $x$. This is first-order stochastic dominance. The result concerns this ordered score. The [initial-rate bound](shape-response.md#sharp-bound-for-a-round-cloud) covers arbitrary measurable regions of the disk at the first instant.

For the positive sign, look at $t=\arctan(1/\lambda_*)$ for the springs or $t=1/\lambda_*$ for free flight. The phase and ordinary velocity increments are

$$
\Phi_* = k X\cdot Y=\frac{k}{2\sqrt3}(BC^2-AC^2),\qquad
(\Delta v_A,\Delta v_B,\Delta v_C)=
\frac{k}{\sqrt3}(C-A,\ B-C,\ A-B).
$$

Putting $\tau=0$ gives

$$
\max_{S,t}\Pr\{AC<BC\}
=\frac12+\frac{\arctan(k/\nu)+k\nu/(k^2+\nu^2)}{\pi}.
$$

For $k=0$ the score keeps its initial law. For a cold classical start $\nu=0$ and $k>0$, taking $\alpha/\beta=k$ and $S=kJ$ instead gives $x=1$ almost surely. The uniqueness statement above assumes positive spread.

## How much energy would a target need?

For springs or free flight, choose a target success probability $H(-\tau)<p<1$ and find $q$ from $H(q)=p$. Since $H$ increases strictly, the target requires $B_*\ge(q+\tau)/(1+q\tau)$. Solving for the least push gives

$$
k_{\min}=\frac{\nu(q+\tau)}{\sqrt{(1-q^2)(1-\tau^2)}},\qquad
\Delta E_{\min}=\frac32 k_{\min}^2.
$$

For example, to put half the cloud beyond $x=1/\sqrt2$ requires $q=0$ and $k=\nu$. That costs exactly the initial mean kinetic energy. The same push puts about $90.9155\%$ of the cloud beyond $x=0$.

## Why this push works

In the coordinates $(X+Y)/\sqrt2$ and $(X-Y)/\sqrt2$, the matrix $J$ acts as $+1$ and $-1$ respectively. The score is the difference of the squared lengths in those two groups, divided by their sum. The winning push expands the first group while focusing the second.

For the positive sign at $\alpha/\beta=\lambda_*$, the two groups have independent isotropic Gaussian laws. Up to a common factor their variances are

$$
c_\pm=(\lambda_*\pm k)^2+\nu^2=2\lambda_*(\lambda_*\pm k).
$$

Start with a score $x_0$ from two independent standard Gaussian triples. Their squared lengths are independent chi-squares with three degrees of freedom. The first as a fraction of their sum is $\mathrm{Beta}(3/2,3/2)$. Consequently $x_0$ has density $2\sqrt{1-x_0^2}/\pi$ and cumulative distribution $H$. Scaling the variances by $c_+,c_-$ gives a score with the law

$$
x_*=\frac{x_0+B_*}{1+B_*x_0}.
$$

Solving $x_*>\tau$ and using symmetry gives the claimed probability. The remaining question is whether any other matrix, including one that treats all six directions differently, can beat it.

## Proof of optimality

### 1. Put the largest variances in the winning directions

If $\beta=0$ the win probability is $H(-\tau)$, strictly below the bound when $k>0$. Otherwise set $\lambda=|\alpha/\beta|$, and write $S'$ for $S$ if $\alpha/\beta\ge0$ or $-S$ otherwise. After discarding the common covariance factor $\beta^2/2$, put

$$
T=\lambda I+S',\qquad C=TT^\top+\nu^2 I.
$$

Let $c_1\ge\cdots\ge c_6>0$ be the eigenvalues of $C$. For a standard normal $g$, the event has the same probability as $g^\top M g>0$ with

$$
M=C^{1/2}(J-\tau I)C^{1/2}.
$$

By inertia $M$ has three positive eigenvalues $p_1\ge p_2\ge p_3$ and three negative ones $-q_1\ge-q_2\ge-q_3$. In the sense of quadratic forms we have

$$
M\preceq (1-\tau)C,\qquad
-M^{-1}\preceq (1+\tau)^{-1}C^{-1}.
$$

They follow by inspecting $J-\tau I$ and its negative inverse. The eigenvalue min–max principle gives

$$
p_i\le(1-\tau)c_i,\qquad q_i\ge(1+\tau)c_{7-i}
\quad (i=1,2,3).
$$

Diagonalize $M$ and use rotational invariance of $g$. Replacing the positive coefficients by their upper bounds and the negative magnitudes by their lower bounds can only increase the probability. The resulting comparison places the three largest variances in the $+1$ eigenspace of $J$. Any strict coefficient change strictly increases the probability, since the independent squared normal coordinates have positive density throughout the positive orthant and both signs occur.

### 2. Reduce all margins to one moment

Write $u_1\ge u_2\ge u_3\ge l_1\ge l_2\ge l_3\ge0$ for the singular values of $T$. The top three variances are $u_i^2+\nu^2$ and the bottom three are $l_i^2+\nu^2$. Take independent uniform unit vectors $U,V$ on the two-sphere and put

$$
W=\sqrt{\sum_i u_i^2 U_i^2},\qquad
P=W^2+\nu^2,\qquad Q=\sum_i(l_i^2+\nu^2)V_i^2.
$$

Conditional on these directions, the two squared Gaussian radii are still independent chi-squares with three degrees of freedom. Write $I_s(a,b)$ for the cumulative beta probability at $s$. With $d=(1+\tau)/(1-\tau)>0$, the conditional win probability after step 1 is

$$
G_d(r)=I_{r/(r+d)}(3/2,3/2),\qquad r=P/Q.
$$

The useful feature is concavity in $r^{3/2}$ for **every** $d>0$. Indeed

$$
\frac{\mathrm dG_d}{\mathrm d(r^{3/2})}
=\frac{16 d^{3/2}}{3\pi(r+d)^3}.
$$

By Jensen the win probability is at most $G_d((\mathbb E r^{3/2})^{2/3})$. For the proposed optimum $r=c_+/c_-$ is constant. It suffices to prove

$$
\mathbb E r^{3/2}\le
\left(\frac{\lambda_*+k}{\nu}\right)^3
=\exp\big(3\operatorname{arsinh}(k/\nu)\big).
$$

### 3. Eliminate the lower three variances

Integrate $\exp(-\sum_i(l_i^2+\nu^2)y_i^2)$ over $\mathbb R^3$ first by coordinates and then in polar coordinates. Dividing by the isotropic integral gives

$$
\mathbb E_V Q^{-3/2}=\prod_i(l_i^2+\nu^2)^{-1/2}.
$$

For $w\ge l\ge0$,

$$
\log\sqrt{\frac{w^2+\nu^2}{l^2+\nu^2}}
\le \operatorname{arsinh}\frac{w-l}{2\nu}.
$$

Take the hyperbolic sine of both sides. The inequality follows from
$(w^2+\nu^2)(l^2+\nu^2)-\nu^2(w+l)^2=(wl-\nu^2)^2$.
For $w>l$ equality requires $wl=\nu^2$.

Since $W\ge l_i$, apply this to each factor and use concavity of $\operatorname{arsinh}$ on the nonnegative axis. With $m=(l_1+l_2+l_3)/3$ we get

$$
\mathbb E_V r^{3/2}
=\prod_i\sqrt{\frac{W^2+\nu^2}{l_i^2+\nu^2}}
\le \exp\left(3\operatorname{arsinh}\frac{W-m}{2\nu}\right).
$$

Write $f(s)=\exp(3\operatorname{arsinh}(s/(2\nu)))$. This is increasing and concave **as a function of $s^3$** for $s\ge0$. To see this, for $s>0$ put $b=s/\sqrt{s^2+4\nu^2}$. The slope with respect to $s^3$ is $f(s)b/s^3>0$. Its logarithmic derivative with respect to $\log s$ is $3b-b^2-2<0$. Continuity includes zero. Jensen therefore reduces the problem to

$$
\mathbb E_U(W-m)^3\le(2k)^3.
$$

### 4. Pay for unequal singular values

Use population means and variances of finite lists. Put $a_i=u_i-m$, $A=\operatorname{mean}(a_i^2)$ and $v=\operatorname{var}(a_i)$. The reverse triangle inequality gives

$$
0\le W-m\le \sqrt L,\qquad L=\sum_i a_i^2 U_i^2.
$$

Here $\mathbb E L=A$ and $\operatorname{var}(L)=\tfrac25\operatorname{var}(a_i^2)$. Indeed each $U_i$ is uniform on $[-1,1]$, so $\mathbb E U_i^4=1/5$ and expanding $(\sum U_i^2)^2=1$ gives $\mathbb E U_i^2U_j^2=1/15$ for $i\ne j$. Also

$$
\operatorname{var}(a_i^2)=\frac19\sum_{i<j}(a_i-a_j)^2(a_i+a_j)^2
\le 6A v,
$$

since $(a_i+a_j)^2\le 2\sum a_i^2=6A$. Cauchy–Schwarz now gives

$$
\big(\mathbb E L^{3/2}\big)^2
\le \mathbb E L\ \mathbb E L^2
\le A^3+\frac{12}{5}A^2v
\le(A+v)^3.
$$

Let $\sigma$ be the list of all six singular values. The trace inequality $\operatorname{tr}T\le\sum_i\sigma_i$ follows from a singular value decomposition. As $\lambda\ge0$,

$$
k^2\ge\frac{\|T-\lambda I\|_F^2}{6}
\ge\frac16\sum_i(\sigma_i-\lambda)^2
\ge\operatorname{var}(\sigma).
$$

Splitting that variance between the two groups gives the final estimate

$$
4\operatorname{var}(\sigma)
=(\operatorname{mean}(u_i)-m)^2+2v+2\operatorname{var}(l_i)
=A+v+2\operatorname{var}(l_i)\ge A+v.
$$

Together these inequalities prove the moment bound and hence the claimed probability for every margin.

### 5. Check equality

For $k>0$, equality forces $v=0$ in step 4 because $12/5<3$, and $\operatorname{var}(l_i)=0$. Write $u,l$ for the two common values. The full budget is used, $u-l=2k$, and $\lambda=(u+l)/2>0$. Step 3 requires $ul=\nu^2$, hence $\lambda=\lambda_*$. Equality in the trace inequality implies $T$ is positive semidefinite. Indeed in a singular value decomposition every positive singular value must have identical left and right singular vectors.

It remains to check orientation. Equality of all six coefficient bounds in step 1 gives

$$
\operatorname{tr}(\Pi_+ C)=c_1+c_2+c_3,\qquad \Pi_+=(I+J)/2,
$$

by taking the trace of $M$. In a $C$ eigenbasis the diagonal entries of $\Pi_+$ lie in $[0,1]$ and sum to three. Since $c_3>c_4$, the only way to attain the displayed sum is to put unit weight on each of the first three eigenvectors. Thus $T=C_{\rm rel}^{1/2}$ with $C_{\rm rel}=C-\nu^2 I$ acts by $u$ on the positive space of $J$ and by $l$ on the negative space. This forces $S'=kJ$ and proves uniqueness.

## Scope and extensions

**Other directions on the shape disk.** Replace $x$ by $n_1 x+n_2 y$ with $n_1^2+n_2^2=1$ and $y=(|Y|^2-|X|^2)/|z|^2$. Use

$$
J_n=\begin{pmatrix}-n_2&n_1\\ n_1&n_2\end{pmatrix}\otimes I_3.
$$

Its eigenvalues are again three $+1$ and three $-1$. The proof applies verbatim for each fixed direction, with its own optimizer $kJ_n$.

**More classical starting laws.** The two initial vectors $(z_0,\xi)$ can jointly have any spherically symmetric law in twelve dimensions with no mass at zero and finite second moment. The common radius cancels from $x(t)$, and the joint direction is exactly that of the Gaussian draw. The cost normalization is unchanged. Spherical symmetry of each vector separately would not guarantee this conclusion.

**Other spatial dimensions, zero margin.** In dimension $n\ge1$, use two $n$-component vectors, $2n$ singular values and budget $\|S\|_F^2/(2n)\le k^2$. For $\tau=0$ the sharp chance is

$$
I_{(1+B_*)/2}(n/2,n/2).
$$

There is a shorter proof for this special margin. Carry out step 1 with two groups of $n$. In each group use independent uniform directions $U,V$ and let $u_i,l_i$ be the upper and lower singular values as before. Put

$$
s^2=\sum_i(u_i-\lambda)^2 U_i^2,\quad
t^2=\sum_i(l_i-\lambda)^2 V_i^2,\quad h=(s+t)/2.
$$

The triangle and reverse triangle inequalities give $P\le(\lambda+s)^2+\nu^2$ and $Q\ge(\lambda-t)^2+\nu^2$. With $z'=\lambda+(s-t)/2$ this implies

$$
\frac{P-Q}{P+Q}\le
\frac{2z'h}{(z')^2+h^2+\nu^2}\le
\frac{h}{\sqrt{h^2+\nu^2}}.
$$

The conditional chance is therefore at most $F_n(h)=I_{(1+h/\sqrt{h^2+\nu^2})/2}(n/2,n/2)$. Its derivative

$$
F_n'(h)=
\frac{\Gamma((n+1)/2)}{\sqrt\pi\,\Gamma(n/2)}
\frac{\nu^n}{(h^2+\nu^2)^{(n+1)/2}}
$$

is positive and decreasing on $h\ge0$. By Jensen and the singular value cost inequality,
$\mathbb E F_n(h)\le F_n(\mathbb E h)\le F_n(\sqrt{\mathbb E[(s^2+t^2)/2]})\le F_n(k)$.
The same two-group push attains it. The all-margin proof above uses the three-dimensional moment estimate.

## What Lean checks

[Focus.lean](../formal/Focus.lean) checks the optimal variances, threshold transformation, scalar variance-ratio and contrast inequalities, and the cost decomposition. Its theorem `PairMotion.Focus.shapeMoment` proves $(\mathbb E L^{3/2})^2\le (2k)^6$ given the singular value budget, second moment formula and Cauchy–Schwarz inequality in step 4. The spectral comparison, integration, probability laws, analytic concavity and physical interpretation remain written arguments.

```sh
cd formal && lean -j1 -DwarningAsError=true Focus.lean
```

## Closest prior results

- [Tyler (1987)](https://doi.org/10.1093/biomet/74.3.579) studies the angular central Gaussian distribution. It is the directional law in step 1. [Díaz-García and Caro-Lopera, Corollary 4.2](https://arxiv.org/pdf/1009.3168#page=6) give related distributions for normalized random Gram matrices.
- [Brodier and Ozorio de Almeida (2004)](https://arxiv.org/abs/quant-ph/0304087) describe classical propagation of the Wigner function under a quadratic Hamiltonian. This accounts for the quantum interpretation of the experiment.
- [Bakirov (1995)](https://doi.org/10.1137/1140058) studies extrema of the distribution function of a ratio of nonnegative Gaussian quadratic forms with equal expectations. The two energies compared here can have different expectations. The constraint here is the cost of changing a common linear map before adding isotropic momentum spread.
- [Székely and Bakirov (2003)](https://doi.org/10.1007/s00440-003-0262-6) optimize probabilities for positive semidefinite Gaussian quadratic forms of fixed expectation. Our win condition is an indefinite quadratic form with a prescribed split of positive and negative directions.

The specific result to check for priority is the simultaneous sharp bound for every threshold under this matrix budget, including its equality case. A search for equivalent results in Gaussian quadratic-form ratios, weighted chi-square comparisons, angular Gaussian laws, shape statistics and wave-packet focusing did not identify that statement. Historical priority remains open.
