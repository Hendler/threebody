import Std

/-!
Three algebraic steps of the issue 3 follow-up. The averaged Jacobian
bounds, spherical integrals and differential equations are external.
-/
namespace PairMotion.Audit
open Std Lean.Grind Lean.Grind.OrderedRing

variable {R : Type} [Field R]

/-- If a segment-average derivative is invertible, equal images
force a zero difference in both time and launch offset. -/
theorem injectiveStep {a b c d s x : R} (det : a*d-b*c ≠ 0)
    (real : a*s+b*x = 0) (imag : c*s+d*x = 0) : s = 0 ∧ x = 0 := by
  have h : (a*d-b*c)*s = 0 := by grind
  have k : (a*d-b*c)*x = 0 := by grind
  grind

/-- At an event the regularized displacement is a multiple r of a
ray (u,v). Squaring to physical separation eliminates the time shift s. -/
theorem separation {a b c d s x u v r : R}
    (real : a*s+b*x = r*u) (imag : c*s+d*x = r*v) :
    ((r*u)^2+(r*v)^2)*(a*v-c*u)^2 = (a*d-b*c)^2*x^2*(u^2+v^2) := by
  have h : r*(a*v-c*u) = (a*d-b*c)*x := by grind
  calc
    _ = (r*(a*v-c*u))^2*(u^2+v^2) := by grind
    _ = _ := by rw [h]; grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

/-- E[L²] = (2 A² + mean(a⁴))/3 for a uniform direction in 4D.
Inputs are the centered moment expansion, variance, fourth-moment
cap and Cauchy–Schwarz. The resulting deficit is strict for v > 0. -/
theorem fourMoment {m v p q M : R}
    (spherical : 3*M = 2*(m^2+v)^2 + (m^4+6*m^2*v+4*m*p+q))
    (hv : 0 < v) (cap : q ≤ 3*v^2) (cs : p^2 ≤ v*q) :
    M < (m^2+2*v)^2 := by
  have square := sq_nonneg (a := m*v-p)
  have bound := mul_nonneg (show 0 ≤ v by grind) (show 0 ≤ 3*v^2-q by grind)
  have hv3 := mul_pos hv (mul_pos hv hv)
  have gap : 0 < v*((m^2+2*v)^2-M) := by
    have id : 3*(v*((m^2+2*v)^2-M)) =
        2*(m*v-p)^2+v^3+3*v*(3*v^2-q)+2*(v*q-p^2) := by grind
    grind
  apply Classical.byContradiction
  intro h
  have bad := mul_nonneg (show 0 ≤ v by grind) (show 0 ≤ M-(m^2+2*v)^2 by grind)
  grind

end PairMotion.Audit
