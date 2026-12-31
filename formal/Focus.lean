import Std

/-!
Finite-time shape probabilities, docs/focus.md. The expected values below
are field elements. We verify the algebra after the spectral comparison,
the two sphere moments and Cauchy–Schwarz. The integration, calculus,
matrix theory and dynamical interpretation are written arguments.
-/

namespace PairMotion.Focus
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- For the two equal groups with opposite pushes, the maximizing
observation ratio gives these variances and their relative contrast. -/
theorem optimalSplit {r k ν : K} (focus : r^2 = k^2+ν^2) :
    let P := (r+k)^2+ν^2
    let Q := (r-k)^2+ν^2
    P = 2*r*(r+k) ∧ Q = 2*r*(r-k) ∧
    (r+k)*(r-k) = ν^2 ∧ r*(P-Q) = k*(P+Q) := by
  dsimp
  grind

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Scaling the two squared lengths maps an initial score x to y.
Pull a threshold τ back to the original score without division. -/
theorem marginTransport {x y B : K} (τ : K)
    (pos : 0 < 1+B*x) (map : (1+B*x)*y = x+B) :
    τ < y ↔ τ-B < x*(1-B*τ) := by
  have gap : (1+B*x)*(y-τ) = x*(1-B*τ)-(τ-B) := by grind
  constructor
  · intro h
    have := mul_pos pos (show 0 < y-τ by grind)
    grind
  · intro h
    by_cases hn : τ < y
    · exact hn
    have := mul_nonneg (show 0 ≤ 1+B*x by grind) (show 0 ≤ τ-y by grind)
    grind

/-- Polynomial inequality behind the log variance-ratio bound. -/
theorem ratioGap (w l ν : K) :
    ν^2*(w+l)^2 ≤ (w^2+ν^2)*(l^2+ν^2) ∧
    (ν^2*(w+l)^2 = (w^2+ν^2)*(l^2+ν^2) ↔ w*l = ν^2) := by
  have gap : (w^2+ν^2)*(l^2+ν^2)-ν^2*(w+l)^2 = (w*l-ν^2)^2 := by grind
  by_cases h : w*l = ν^2
  · grind
  have := sq_pos (show w*l-ν^2 ≠ 0 by grind)
  grind

/-- The sharp contrast used for the zero-margin result in any dimension.
The desired fraction is compared after clearing positive denominators. -/
theorem bestContrast {h r ν : K} (z : K) (pos : 0 < h)
    (radius : r^2 = h^2+ν^2) :
    2*z*h*r ≤ h*(z^2+h^2+ν^2) ∧
    (2*z*h*r = h*(z^2+h^2+ν^2) ↔ z = r) := by
  have gap : h*(z^2+h^2+ν^2)-2*z*h*r = h*(z-r)^2 := by grind
  by_cases eq : z = r
  · grind
  have := mul_pos pos (sq_pos (show z-r ≠ 0 by grind))
  grind

/-- Subtract the mean of the bottom three singular values from all
six, giving top x,y,z and bottom p,q,r. The shift t is λ minus that
same mean. A and v are the top mean square and population variance.
The remaining cost pays for the bottom variance and the mean shift. -/
theorem splitCost {x y z p q r t A v D : K} (center : p+q+r = 0)
    (mean : 3*A = x^2+y^2+z^2)
    (variance : 9*v = (x-y)^2+(y-z)^2+(z-x)^2)
    (cost : 6*D = (x-t)^2+(y-t)^2+(z-t)^2+(p-t)^2+(q-t)^2+(r-t)^2) :
    9*(4*D-A-v) = 6*(p^2+q^2+r^2)+(x+y+z-6*t)^2 := by
  have h : (p+q+r)*t = 0 := by grind
  grind

private theorem pairWeight (x y z : K) :
    (x^2-y^2)^2 ≤ 2*(x^2+y^2+z^2)*(x-y)^2 := by
  have gap : 2*(x^2+y^2+z^2)*(x-y)^2 - (x^2-y^2)^2 =
      ((x-y)^2)^2 + 2*(z*(x-y))^2 := by grind
  have a := sq_nonneg (a := (x-y)^2)
  have b := sq_nonneg (a := z*(x-y))
  grind

/-- L = x²U₁² + y²U₂² + z²U₃² on the unit sphere. Its second moment
M uses E Uᵢ⁴ = 1/5 and E Uᵢ²Uⱼ² = 1/15 for distinct indices. -/
theorem angularVariance {x y z A v M : K}
    (mean : 3*A = x^2+y^2+z^2)
    (variance : 9*v = (x-y)^2+(y-z)^2+(z-x)^2)
    (moment : 15*M = 3*(x^4+y^4+z^4)+2*(x^2*y^2+y^2*z^2+z^2*x^2)) :
    5*(M-A^2) ≤ 12*A*v := by
  have a := pairWeight x y z
  have b := pairWeight y z x
  have c := pairWeight z x y
  have h : 9*(5*(M-A^2)) =
      2*((x^2-y^2)^2+(y^2-z^2)^2+(z^2-x^2)^2) := by grind
  have j : 9*(12*A*v) =
      4*(x^2+y^2+z^2)*((x-y)^2+(y-z)^2+(z-x)^2) := by grind
  grind

/-- From the variance bound and Cauchy–Schwarz on L^{1/2} and L,
bound the square of the three-halves moment N. A nonzero variance v
forces strict loss even when all the cost B is spent. -/
theorem momentBound {A v M N B : K} (ha : 0 ≤ A) (hv : 0 ≤ v)
    (budget : A+v ≤ B) (variance : 5*(M-A^2) ≤ 12*A*v)
    (cs : N^2 ≤ A*M) :
    N^2 ≤ B^3 ∧ (N^2 = B^3 → v = 0 ∧ A = B) := by
  have h := mul_le_mul_of_nonneg_left variance ha
  have av := mul_nonneg ha hv
  have loss := mul_nonneg hv (show 0 ≤ 3*A^2+15*A*v+5*v^2 by
    have a := sq_nonneg (a := A)
    have b := sq_nonneg (a := v)
    grind)
  have bound : N^2 ≤ (A+v)^3 := by grind
  have mono : (A+v)^3 ≤ B^3 := by
    have t := mul_nonneg (show 0 ≤ B-(A+v) by grind)
      (show 0 ≤ B^2+B*(A+v)+(A+v)^2 by
        have i := sq_nonneg (a := B)
        have j := sq_nonneg (a := A+v)
        have k := mul_nonneg (show 0 ≤ B by grind) (show 0 ≤ A+v by grind)
        grind)
    grind
  refine ⟨Std.le_trans bound mono, ?_⟩
  intro eq
  have vz : v = 0 := by
    by_cases hn : v = 0
    · exact hn
    have strict := mul_pos (show 0 < v by grind)
      (show 0 < 3*A^2+15*A*v+5*v^2 by
        have i := sq_nonneg (a := A)
        have j := sq_pos hn
        grind)
    grind
  refine ⟨vz, ?_⟩
  by_cases hn : A = B
  · exact hn
  have strict := mul_pos (show 0 < B-(A+v) by grind)
    (show 0 < B^2+B*(A+v)+(A+v)^2 by
      have i := sq_pos (show B ≠ 0 by grind)
      have j := mul_nonneg (show 0 ≤ B by grind) (show 0 ≤ A+v by grind)
      have k := sq_nonneg (a := A+v)
      grind)
  grind

/-- Combine the six singular value budget, the sphere moments and
Cauchy–Schwarz to prove (E L^{3/2})² ≤ (2k)⁶. -/
theorem shapeMoment {x y z p q r t k D A v M N : K}
    (center : p+q+r = 0)
    (mean : 3*A = x^2+y^2+z^2)
    (variance : 9*v = (x-y)^2+(y-z)^2+(z-x)^2)
    (cost : 6*D = (x-t)^2+(y-t)^2+(z-t)^2+(p-t)^2+(q-t)^2+(r-t)^2)
    (budget : D ≤ k^2)
    (moment : 15*M = 3*(x^4+y^4+z^4)+2*(x^2*y^2+y^2*z^2+z^2*x^2))
    (cs : N^2 ≤ A*M) :
    N^2 ≤ (2*k)^6 := by
  have ha : 0 ≤ A := by
    have a := sq_nonneg (a := x)
    have b := sq_nonneg (a := y)
    have c := sq_nonneg (a := z)
    grind
  have hv : 0 ≤ v := by
    have a := sq_nonneg (a := x-y)
    have b := sq_nonneg (a := y-z)
    have c := sq_nonneg (a := z-x)
    grind
  have cap : A+v ≤ 4*k^2 := by
    have split := splitCost center mean variance cost
    have a := sq_nonneg (a := p)
    have b := sq_nonneg (a := q)
    have c := sq_nonneg (a := r)
    have d := sq_nonneg (a := x+y+z-6*t)
    grind
  have h := (momentBound ha hv cap (angularVariance mean variance moment) cs).1
  rw [show (2*k)^6 = (4*k^2)^3 by grind]
  exact h

end PairMotion.Focus
