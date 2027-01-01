# The moving plane of three gravitating bodies

[3D experiment](https://hendler.github.io/threebody/) · [One page](../moving-plane.pdf) · [Preprint](precession.pdf) · [LaTeX](precession.tex) · [Python](../scripts/triangle.py) · [Lean](../formal/Plane.lean)

Draw a triangle between three bodies. Make the table through their center of mass perpendicular to their total angular momentum. Watch where the triangle's plane cuts the table.

**In a genuinely three-dimensional orbit that line turns only one way.** If the longest side is $D$, the total mass is $M$ and the magnitude of angular momentum is $J$, the line turns at least $4J/(MD^2)$ radians per time unit. This even gives a deadline for its next half-turn if we know how far apart the bodies can get.

**Which triangle turns slowest?** Fix the masses, $J$, the shortest side $\ell$ and the longest side $D$. Put a body of maximum mass opposite the short side of an isosceles triangle. This shape can attain the minimum instantaneous rate. For equal masses the minimum is $9J/[2M(D^2-\ell^2/4)]$. The [proof for arbitrary masses](#which-triangle-turns-slowest) uses the signs of three numbers that sum to zero.

## A complete model with two moving arrows

Use three positive point masses interacting by Newtonian gravity in ordinary 3D space. Work on a collision-free interval. Let $A,B,C$ denote their positions, $m_A,m_B,m_C$ their masses, and $M=m_A+m_B+m_C$.

Define each directed side by its **opposite** vertex,

$$
e_A=C-B,\qquad e_B=A-C,\qquad e_C=B-A=-e_A-e_B .
$$

Store the first two arrows and their velocities. Compute $f_i=e_i/|e_i|^3$. Each arrow follows the same rule,

$$
\ddot e_i=G\left[m_i(f_A+f_B+f_C)-M f_i\right].
$$

For example $\ddot B/G=m_C f_A-m_A f_C$ and $\ddot C/G=m_A f_B-m_B f_A$. Subtract the first from the second to get the rule for $e_A$. The other two follow by cycling the names. The three right-hand sides sum to zero, as the sides must.

The center of mass $R(t)=R(0)+t\dot R(0)$ coasts. To recover the full motion use

$$
A=R+(m_Ce_B-m_Be_C)/M,\qquad B=A+e_C,\qquad C=A-e_B.
$$

The same linear formula recovers velocities. The state is twelve relative numbers in 3D, plus six numbers for the center and its drift. This is exactly the information in the three original positions and velocities. No extra spatial direction or fixed central body appears. Putting A at the center of the **screen** just subtracts its position for display. The accelerations in the moving view are differences, so A's acceleration has already been accounted for.

Changing any mass or starting velocity predicts a new orbit without fitting a new force. Given exact initial data the equations determine one regular solution up to a singularity. They still require integration in general. Errors in initial data and numerical steps can grow. The separate [distance experiment](pair-motion.md) asks what can be inferred if parts of those data are missing.

The same rule can also be used [in reverse to infer the three masses](weighing.md). The [laser comparison](laser.md) tests a forward prediction against measurements. The [January replay](moon.md) shows how solar gravity affects agreement with a reference orbit.

## The speed of the gold line

Let $q_i$ and $v_i$ be positions and velocities measured from the moving center. Thus $\sum m_i q_i=\sum m_i v_i=0$. The precession argument works for **any smooth central pair forces** of the form

$$
m_i\dot v_i=\sum_{j\ne i} f_{ij}(t,q,v)(q_j-q_i),\qquad f_{ij}=f_{ji}.
$$

Newtonian gravity uses $f_{ij}=Gm_i m_j/|q_i-q_j|^3$. The two forces in a pair cancel and produce zero total torque, so

$$
\mathbf J=\sum_i m_i q_i\times v_i,\qquad J=|\mathbf J|
$$

are constant. By **nonplanar** we mean that there is no fixed plane containing all $q_i$ throughout the motion. If all positions and velocities belonged to one plane at a single instant, the force formula would keep every acceleration in that plane whenever the state lies in it. Uniqueness forward and backward in time would keep the solution there throughout the interval.

Let $n$ be any smooth nonzero normal to the triangle. Off a lineup take $n=e_A\times e_B$. The length and sign of the normal do not matter. Define

$$
w_i=v_i\cdot n=-q_i\cdot \dot n,\qquad d=\mathbf J\times n .
$$

The first equality involving $\dot n$ follows by differentiating $q_i\cdot n=0$. Two vector identities now do all the work,

$$
\begin{aligned}
\mathbf J\cdot(n\times\dot n)
 &=\sum_i m_i[(q_i\cdot n)(v_i\cdot\dot n)-(q_i\cdot\dot n)(v_i\cdot n)]\\
 &=\sum_i m_i w_i^2 = S,\\
d &= -\sum_i m_i w_i q_i .
\end{aligned}
$$

If $S=0$, all three velocities lie in the plane of the positions, which would make the motion planar. Thus $S>0$, and $d\cdot\dot n=S$ implies $d\ne0$ and $J>0$. In particular the two planes cannot coincide in a nonplanar orbit.

The vector $d$ lies along the intersection of the moving plane with the fixed plane $\mathbf J^\perp$. Choose the positive direction of rotation by the right-hand rule about $\mathbf J$. Follow the angle $\phi$ of the **line** continuously, unwrapping it modulo $\pi$. Its derivative is

$$
\dot\phi=\frac{(\mathbf J/J)\cdot(d\times\dot d)}{|d|^2}
=\frac{J\,\mathbf J\cdot(n\times\dot n)}{|d|^2}
=\frac{J S}{|d|^2}>0.
$$

This is a statement about the line of intersection. A body can reverse its apparent motion, and the triangle's inclination can rise or fall.

### A sharp lower bound using just the diameter

Project $q_i$ onto the direction of $d$ and subtract the midpoint of the projected span. The resulting coordinates satisfy $|x_i|\le D/2$ for $D=\max_i|e_i|$. The shift cancels because $\sum m_i w_i=0$. Cauchy–Schwarz yields

$$
|d|^2=\left(\sum_i m_i x_i w_i\right)^2
\le S\sum_i m_i x_i^2\le S M D^2/4
\quad\Longrightarrow\quad
\boxed{\dot\phi\ge 4J/(M D^2)} .
$$

For sharpness take masses $(2,1,1)$ at $(1,0,0),(0,a,0),(0,-a,0)$ with $z$ components of velocity $(1,-1,-1)$, all other velocity components zero. For $0<a<1/2$ this is a nonsingular spatial initial state. With a unit normal, $J=2$, $S=4$, $|d|=2$, $D^2=1+a^2$. Thus the rate is $2$ and the bound is $2/(1+a^2)$. Taking $a$ arbitrarily small proves that **no universal constant larger than four works**. The limiting collision is never used as an initial state.

### If the individual masses are available

Replace $M/4$ by $W=\max_i m_i(M-m_i)/M$. The sharper inequality is

$$
\dot\phi\ge \frac{J}{W D^2}.
$$

For equal masses the coefficient in front of $J/(MD^2)$ rises from $4$ to $9/2$. To prove it, set $p_i=m_iw_i$. Since $\sum p_i=0$, Cauchy–Schwarz on the other two terms gives

$$
p_i^2\le (M-m_i)(S-p_i^2/m_i),\qquad p_i^2\le W S.
$$

Sort the projections as $x_1\le x_2\le x_3$. Then
$\sum x_i p_i=-(x_2-x_1)p_1+(x_3-x_2)p_3$ has magnitude at most $D\sqrt{W S}$. This proves the stronger bound. [Lean](../formal/Plane.lean) checks this argument after sorting.

It is sharp for **each fixed mass triple**. Choose $i$ attaining $W$, place it at $(1,0,0)$ and the others at $(0,a m_k,0)$ and $(0,-a m_j,0)$. Give only $i$ unit velocity along $z$. After centering, each normal velocity equals the corresponding $x$ coordinate. The weighted $xy$ cross term vanishes, so $S=J=|d|=W$ with a unit normal. The rate equals 1 and $D\to1$ as $a\to0^+$.

### Which triangle turns slowest?

Suppose every distance $r_{ij}=|q_i-q_j|$ lies in $[\ell,D]$, with $0<\ell\le D$. Write the masses in decreasing order $a\ge b\ge c$, so $W=a(b+c)/M$. The **exact minimum instantaneous speed** is

$$
\dot\phi_{\min}=\frac{J}{K(D,\ell)},\qquad
K(D,\ell)=\frac{I_*+\sqrt{I_*^2-(abc/M)\ell^2(4D^2-\ell^2)}}2,
\qquad I_*=WD^2+(bc/M)\ell^2 .
$$

The key to the optimization is that the three normal momenta $p_i=m_iw_i$ sum to zero. Expand the squared distances to get

$$
\frac{J}{\dot\phi}
=\frac{|\sum_i p_iq_i|^2}{\sum_i p_i^2/m_i}
=\frac{-\sum_{i<j}p_i p_j r_{ij}^2}{\sum_i p_i^2/m_i}.
$$

After relabeling and possibly reversing all signs, the three momenta have the form $(-x-y,x,y)$ with $x,y\ge0$. Two edges have nonnegative coefficients and the third has a nonpositive one. To maximize the numerator, set the first two lengths to $D$ and the third to $\ell$. This really is a triangle. Pair the largest square $(x+y)^2$ with the largest mass $a$ to minimize the denominator, then name the remaining two variables according to masses $b,c$.

The resulting upper bound is the maximum over all real $(x,y)\ne(0,0)$ of

$$
\frac{D^2(x+y)^2-\ell^2xy}{(x+y)^2/a+x^2/b+y^2/c}.
$$

This bound is attained. On the isosceles triangle with mass $a$ opposite $\ell$, the fraction is exactly the original quotient for **every** real pair $x,y$. Give each mass velocity $(p_i/m_i)n$ for a unit normal $n$ and scale all velocities to set $J$. The maximum is the larger root of $k^2-I_*k+(abc/M)\ell^2(D^2-\ell^2/4)=0$ by the two-by-two matrix calculation in the [preprint](precession.pdf).

For a simpler estimate put $W_-=\min_i m_i(M-m_i)/M$. The preprint proves

$$
K(D,\ell)\le WD^2-W_-\ell^2/4 .
$$

For equal masses $x=y$ attains equality. This gives a useful converse for an equal-mass triple. If $D$ is the actual diameter and the ratio $J/(WD^2\dot\phi)$ is at least $0.99$, two bodies must be within one fifth of the diameter. The result describes an instant. The optimizing shape can change as the system evolves.

### The instant when all three points line up

At a straight configuration the positions alone do not define a plane. In a nonplanar motion the velocities single out the continuation. Suppose the two arrows are $x(t_0)=a e$ and $y(t_0)=b e$ on a unit line $e$. The vectors $e,\dot x,\dot y$ must span space at $t_0$. Otherwise all relative positions and velocities would lie in a plane. Thus

$$
N=x\times y,\qquad N(t_0)=0,\qquad \dot N(t_0)=e\times(a\dot y-b\dot x)\ne0.
$$

At least one component of $N$ has a nonzero derivative, so the zero is isolated. There can only be **finitely many lineups on a compact collision-free interval**. Otherwise distinct zeros would accumulate at a point in the interval. Continuity would make that point a zero too, contradicting isolation.

Use $n(t)=N(t)/(t-t_0)$ nearby, with value $\dot N(t_0)$ at the crossing. The integral formula

$$
n(t)=\int_0^1\dot N(t_0+s(t-t_0))\,ds
$$

shows that $n$ stays smooth. It is nonzero near $t_0$, and $q_i\cdot n=0$ still holds by continuity. All the preceding identities apply at the crossing. The sign change of the raw cross product does not reverse the unoriented line.

In fact $q_i=x_i e$ there, so $w_i=-x_i e\cdot\dot n=\lambda x_i$. Writing $I=\sum m_i|q_i|^2$ gives $S=\lambda^2 I$, $|d|^2=\lambda^2 I^2$ and the exact crossing rate **$\dot\phi=J/I$**.

### A bound on waiting time

If the solution exists without collision for the next $\pi W R^2/J$ time units and no side exceeds $R$ during that interval, the line must sweep at least a half-turn. If every side stays between $\ell$ and $R$, the same conclusion holds in time $\pi K(R,\ell)/J$. In particular, a bounded, forever regular nonplanar triple must keep crossing every fixed line through the center in the reference plane. A finite simulation alone cannot prove that an orbit stays bounded forever.

## How the simulation checks it

The [browser solver](../web/triangle.js) and [Python solver](../scripts/triangle.py) use velocity Verlet. At each step they add half the change in velocity, move the two arrows, then add the remaining half using the new accelerations. They use the exact inverse-square law with no softening. A coarse-step guard interrupts close encounters. The guard is a numerical precaution, not an error certificate.

The [test suite](../scripts/test_pair_triangle.py) independently integrates ordinary Cartesian Newton equations using fourth-order Runge–Kutta. It permutes labels and changes the center's position and velocity, checks all four orbits, and compares two measurements of the sweep. One sums the angles between successive lines modulo $\pi$. The other integrates the formula for $\dot\phi$. Near a planar trajectory the intersection is ill-conditioned. A slow camera can also miss a half-turn between samples. The browser withholds totals when it detects an unresolved rotation.

| Experiment | What to look for |
|---|---|
| Tumbling triangle | Unequal masses and a changing inclination. Choose **Down the axis**, then show **Past triangles**. |
| Straight through | C passes through the middle of AB. At time zero the velocity information gives a rate of $0.93$. |
| Figure eight | All bodies stay in one fixed plane. A change in the sign of the raw normal at a lineup has no physical spin significance. |
| Equilateral orbit | The sides stay equal up to integration error. The two planes coincide. |

Set $G=1$. The default uses $m=(1,1.25,0.75)$, initial positions $(-1,-0.55,0),(0.96,-0.48,0),(0.18,1,0)$ and velocities $(0.28,-0.52,-0.65),(0.28,0.49,-0.18),(-0.58,0.03,0.65)$. Run for nine time units. The [figure script](../scripts/paper_data.py) uses 4,320 steps, repeats with twice as many and checks the final positions against direct integration. The measured sweep is about 582.6° and the integrated universal lower bound about 224.4°. Both numbers are numerical approximations. The proof is independent of them.

A uniform common acceleration changes only the center. Differential wind, drag, lift and other forces generally change angular momentum. The fixed-axis bound should not be used in that setting without checking its hypotheses. The [spin experiment](https://hendler.github.io/threebody/#spin) and [forecast bounds](forecast.md) handle separate questions with outside forces.

## Precedents and scope

The relative equations are established mechanics. See [Drory, *Pair Space in Classical Mechanics I*](https://arxiv.org/abs/2410.14737). [Hsiang and Straume, equation (54)](https://arxiv.org/pdf/math-ph/0608060#page=17) give the precession rate in principal coordinates, which already implies its sign away from singular configurations. [Montgomery](https://arxiv.org/abs/dg-ga/9510005) treats the related reconstruction of orientation. The figure-eight data come from [Montgomery's page crediting Simó](https://people.ucsc.edu/~rmont/Nbdy/NbdyC1.html).

This note emphasizes an elementary sum-of-squares derivation, the sharp diameter constants, the isosceles optimizer with prescribed separation bounds, the half-turn bound and the explicit straight-crossing formula. Priority for these refinements has not been established. The [formal scope](../formal/README.md) separates the Lean statements from the calculus, physical interpretation and numerical evidence. The [preprint](precession.pdf) supplies the optimization and continuation proofs.
