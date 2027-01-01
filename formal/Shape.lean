import Std

/-!
Algebra of the shape response. The variables live in a field. Spatial rotation
averaging, calculus and the probability statements are in docs/shape-response.md.
-/

namespace PairMotion.Shape
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- The normalized Gram matrix is a disk. a,b,c are X·X, Y·Y, X·Y. -/
theorem disk (a b c : K) :
    (a+b)^2 - ((2*c)^2+(b-a)^2) = 4*(a*b-c^2) := by
  grind

/-- A pair impulse from squared side lengths a,b,c gives the two
components of the same traceless phase. r is the squared Jacobi radius. -/
theorem pairPhase {r a b c x y k : K} (u v : K)
    (hx : 3*r*x = k*(a-b)) (hy : 3*r*y = a+b-2*c) :
    3*r*(u*x+v*y) = (k*u+v)*a+(v-k*u)*b-2*v*c := by
  grind

/-- One Cartesian component of the averaged kick. Return derivatives of
R², the two shape numerators and the squared velocity cost. -/
theorem kick (X Y a u v : K) :
    let p := (a-v)*X+u*Y
    let q := u*X+(a+v)*Y
    let r := X^2+Y^2
    let x := 2*X*Y
    let y := Y^2-X^2
    2*(X*p+Y*q) = 2*(a*r+u*x+v*y) ∧
    2*(p*Y+X*q) = 2*(a*x+u*r) ∧
    2*(Y*q-X*p) = 2*(a*y+v*r) ∧
    p^2+q^2 = (a^2+u^2+v^2)*r+2*a*(u*x+v*y) := by
  dsimp
  grind

/-- After summing the component identities, the quotient rule cancels
the isotropic expansion a. x,y are now normalized disk coordinates. -/
theorem response {r dr x y dx dy a u v : K}
    (nr : r ≠ 0) (radius : dr = 2*r*(a+u*x+v*y))
    (horizontal : r*dx+x*dr = 2*r*(a*x+u))
    (vertical : r*dy+y*dr = 2*r*(a*y+v)) :
    dx = 2*(u-(u*x+v*y)*x) ∧ dy = 2*(v-(u*x+v*y)*y) := by
  have hx : r*(dx-2*(u-(u*x+v*y)*x)) = 0 := by grind
  have hy : r*(dy-2*(v-(u*x+v*y)*y)) = 0 := by grind
  grind

/-- The two averages are sufficient to identify the response.
A,B,C are the entries of I-E[d dᵀ]. p,q are mean shape rates. -/
theorem identify {A B C p q u v : K}
    (first : p = 2*(A*u+B*v)) (second : q = 2*(B*u+C*v)) :
    C*p-B*q = 2*(A*C-B^2)*u ∧ A*q-B*p = 2*(A*C-B^2)*v := by
  grind

/-- The shape numerators of an initially round Gaussian after the
harmonic flow. w is the added isotropic variance from the momentum spread.
The determinant is a sum of squares. -/
theorem springs (c s u v w : K) :
    let xx := (c-s*v)^2+(s*u)^2+w
    let yy := (s*u)^2+(c+s*v)^2+w
    let xy := (c-s*v)*s*u+s*u*(c+s*v)
    let k := s^2*(u^2+v^2)
    xx+yy = 2*(c^2+k+w) ∧ xy = 2*c*s*u ∧ yy-xx = 4*c*s*v ∧
    xx*yy-xy^2 = (c^2-k)^2+2*w*(c^2+k)+w^2 := by
  dsimp
  grind

section Bounds
variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- For the pure rightward push there is no need to average orientations.
The horizontal shape velocity increases for every interior x. -/
theorem rightKick {k x dx : K} (pos : 0 < k) (inside : x^2 < 1)
    (rate : dx = 2*(k-(k*x+0)*x)) :
    dx = 2*k*(1-x^2) ∧ 0 < dx := by
  have h := mul_pos pos (show 0 < 1-x^2 by grind)
  grind

/-- Strict identifiability when the mean of |d|² is less than one.
xx, xy, yy are the three second moments. -/
theorem determinant {xx xy yy : K} (diskMean : xx+yy < 1)
    (cs : xy^2 ≤ xx*yy) :
    0 < (1-xx)*(1-yy)-xy^2 := by
  grind

/-- For a radial start the cost is the squared matrix norm divided by
six. x,y,z are the three diagonal entries of its cross block, counted
twice. m is the sum of squares outside these six positions. -/
theorem crossBlock {x y z u m cost : K} (trace : 3*u = x+y+z)
    (norm : 6*cost = 2*(x^2+y^2+z^2)+m) (rest : 0 ≤ m) :
    u^2 ≤ cost := by
  have h : 18*(cost-u^2) = 2*((x-y)^2+(y-z)^2+(z-x)^2)+3*m := by grind
  have a := sq_nonneg (a:=x-y)
  have b := sq_nonneg (a:=y-z)
  have c := sq_nonneg (a:=z-x)
  grind

/-- Cost is divided by the mean squared radius. b is the dot product
of the response with the radius-squared weighted mean shape. The remainder
n is the cost of the component removed by spatial averaging. -/
theorem leastCost {cost n a b u v : K} (hn : 0 ≤ n)
    (decomp : cost = a^2+u^2+v^2+2*a*b+n) :
    u^2+v^2-b^2 ≤ cost ∧ (cost = u^2+v^2-b^2 ↔ a = -b ∧ n = 0) := by
  have eq : cost-(u^2+v^2-b^2) = (a+b)^2+n := by grind
  by_cases h : a+b = 0
  · grind
  have sq := sq_pos h
  grind

/-- With a radial start, pi times the event rate is 4u. At fixed
normalized cost the upper limit is attained precisely for a horizontal
push with no wasted motion. -/
theorem speedLimit {p rate u v waste cost : K}
    (slope : p*rate = 4*u) (hw : 0 ≤ waste)
    (budget : cost = u^2+v^2+waste) :
    (p*rate)^2 ≤ 16*cost ∧ ((p*rate)^2 = 16*cost ↔ v = 0 ∧ waste = 0) := by
  rw [slope]
  have eq : 16*cost-(4*u)^2 = 16*(v^2+waste) := by grind
  by_cases h : v = 0
  · subst v
    grind
  have sq := sq_pos h
  grind

end Bounds
end PairMotion.Shape
