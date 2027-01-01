import Std

/-! Algebra for the fitted direction and the transverse-perturbation result.
The ODE, variational equation and numerical estimates are written arguments. -/
namespace PairMotion.Curve
open Std Lean.Grind Lean.Grind.OrderedRing
variable {K : Type} [Field K]

/-- F = r/|r|³. Contracting the second derivative with F eliminates
the vector quantities. R = |r|², U = |v|², D = r·a, W = r·v.
The left side is R² F·F''/|F|² after differentiation. -/
theorem curvature (R U D W k : K)
    (fit : k*R^2 = (3*U+2*D)*R-9*W^2) :
    D*R-6*W^2+15*W^2-3*(U+D)*R+k*R^2 = 0 := by grind

/-- Changing only the out-of-plane components changes the dot product
only at quadratic order in the perturbation. -/
theorem vertical (a b c d s t e : K) :
    a*c+b*d+(e*s)*(e*t) = a*c+b*d+e^2*(s*t) := by grind

/-- If the three directed differences of vertical displacements sum to
zero, equal force coefficients reduce their relative acceleration to one
oscillator, whatever the masses. -/
theorem oscillator {x y z : K} (m n p f : K) (closure : x+y+z = 0) :
    m*(f*y+f*z)-(n+p)*(f*x) = -(m+n+p)*f*x := by grind

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Given F·F'' = -k F·F, a different scalar incurs strictly higher
squared mismatch. A = |F|², B = F·F'', C = |F''|². -/
theorem bestFit {A B C k j : K} (positive : 0 < A) (fit : B+k*A = 0)
    (other : j ≠ k) :
    C+2*k*B+k^2*A < C+2*j*B+j^2*A := by
  have h := mul_pos positive (sq_pos (show j-k ≠ 0 by grind))
  have id : (C+2*j*B+j^2*A)-(C+2*k*B+k^2*A) = A*(j-k)^2 := by grind
  grind

end PairMotion.Curve
