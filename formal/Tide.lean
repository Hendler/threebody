import Std

/-!
Algebra for docs/symmetric-tide.md. Distances, dot products and norms
refer to the exact field. Numerical error estimates and the integration
of the orbit are separate from these polynomial identities.
-/

namespace PairMotion.Tide
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- Rationalize a³−b³ using the dot product of the two stored vectors. -/
theorem polarization {a b p q r x y z : K}
    (u : a^2 = (x+p)^2+(y+q)^2+(z+r)^2)
    (v : b^2 = (x-p)^2+(y-q)^2+(z-r)^2) :
    (a+b)*(a^3-b^3) = 4*(p*x+q*y+r*z)*(a^2+a*b+b^2) := by
  have d : a^2-b^2 = 4*(p*x+q*y+r*z) := by grind
  rw [← d]
  grind

/-- One component of the exact half-difference of the pulls.
H+T and H−T are the two force components. -/
theorem symmetric {a b p z H T : K}
    (u : a^3*(H+T) = z+p) (v : b^3*(H-T) = z-p) :
    (a^3+b^3)*T = 2*p-(a^3-b^3)*H := by grind

/-- The same component for a blend of the two pulls with weight w. -/
theorem blend {a b p z U V : K} (w : K)
    (u : a^3*U = z+p) (v : b^3*V = z-p) :
    ((1-w)*a^3+w*b^3)*(U-V) =
      2*p-(a^3-b^3)*(w*U+(1-w)*V) := by grind

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- The geometric constants obey Q ≤ Ph. The hypothesis is their
cross-multiplied relation and also allows the case h=P=Q=0. -/
theorem constants {a b P Q h : K} (ha : 0 < a) (hP : 0 ≤ P) (hh : 0 ≤ h)
    (relation : (a^2+b^2)*Q = 2*a*b*h*P) : Q ≤ P*h := by
  have gap := mul_nonneg (sq_nonneg (a := a-b)) (mul_nonneg hP hh)
  have a2 := mul_pos ha ha
  have b2 := sq_nonneg (a := b)
  apply Classical.byContradiction
  intro bad
  have := mul_pos (show 0 < a^2+b^2 by grind) (show 0 < Q-P*h by grind)
  grind

/-- The expanded ratio is largest at c=h, after squaring and
clearing positive denominators. -/
theorem rayMaximum {c h P Q : K} (hh : 0 ≤ h) (hc : h ≤ c)
    (hP : 0 ≤ P) (bound : Q ≤ P*h) :
    (c+P)^2*(h^2+Q) ≤ (h+P)^2*(c^2+Q) := by
  have pc := mul_le_mul_of_nonneg_left hc hP
  have u := mul_nonneg (show 0 ≤ h+P by grind) (show 0 ≤ P*c-Q by grind)
  have v := mul_nonneg (show 0 ≤ c+P by grind) (show 0 ≤ P*h-Q by grind)
  have := mul_nonneg (show 0 ≤ c-h by grind)
    (show 0 ≤ (h+P)*(P*c-Q)+(c+P)*(P*h-Q) by grind)
  grind

/-- For unequal radii the symmetric bound is strictly less than two. -/
theorem twoBound {a b : K} (ha : 0 < a) (hb : 0 < b) (hne : a ≠ b) :
    4*a^2*b^2 < (a+b)*(a^3+b^3) := by
  have h := mul_pos ha hb
  have aa := sq_nonneg (a := a)
  have bb := sq_nonneg (a := b)
  have := mul_pos (sq_pos (show a-b ≠ 0 by grind))
    (show 0 < a^2+3*a*b+b^2 by grind)
  grind

/-- Every other fixed blend exceeds two for some same-ray geometry.
Choose radii a=1+2w and b=2. The conclusion is the polynomial
inequality obtained after clearing the denominator in the ray ratio. -/
theorem otherBlend {w : K} (hw : 0 ≤ w) (unequal : 2*w ≠ 1) :
    let a := 1+2*w
    0 < a ∧ a ≠ 2 ∧ (a+2)*((1-w)*a^3+8*w) < 8*a^2 := by
  let a := 1+2*w
  have pos : 0 < a := by unfold a; grind
  have diff : a ≠ 2 := by unfold a; grind
  have gap : 2*(8*a^2-(a+2)*((1-w)*a^3+8*w)) =
      (a-2)^2*(a^3+3*a^2+2*a+4) := by unfold a; grind
  have aa := mul_pos pos pos
  have aaa := mul_pos aa pos
  have := mul_pos (sq_pos (show a-2 ≠ 0 by grind))
    (show 0 < a^3+3*a^2+2*a+4 by grind)
  exact ⟨pos, diff, by grind⟩

end PairMotion.Tide
