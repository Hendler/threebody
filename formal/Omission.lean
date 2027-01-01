import Std

/-!
Conditional algebra of dropping planet-planet pairs. The integral
estimates and the Newtonian chain rule are in docs/omission.md. The
relativistic and rotating-figure calculations are separate numerical tests.
-/
namespace PairMotion.Omission
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- One component of the fourth derivative of the Moon-Earth vector.
For planet p, mp and ep are the corresponding entries of DF from p to
Moon and Earth. f is one component of F(q-p). Apply for each input
component and sum over planet pairs. -/
theorem pairContribution (p q mp ep mq eq f : K) :
    let ap := q*f
    let aq := -p*f
    (p*mp*ap + q*mq*aq) - (p*ep*ap + q*eq*aq) =
      p*q*((mp-ep)-(mq-eq))*f := by
  dsimp
  grind

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- h = T². M and N bound the position differences after division by
t² (all bodies) and t⁴ (core), respectively. B bounds the omitted
accelerations. L bounds the retained field's sensitivity, E the influence
of the other planets on the core. D is a core relative-position error.
Eliminate M and N from the results of double integration. -/
theorem shortArc {h M N B L E D : K}
    (nonneg : 0 ≤ E) (short : L*h < 12)
    (allBodies : 12*M ≤ 6*B + L*h*M)
    (core : 60*N ≤ 5*E*M + 2*L*h*N)
    (relative : D ≤ 2*N*h*h) :
    (12-L*h)*(30-L*h)*D ≤ 30*E*B*h*h := by
  have hp : 0 ≤ 12-L*h := by grind
  have hq : 0 ≤ 30-L*h := by grind
  have hh : 0 ≤ h*h := by have := sq_nonneg (a:=h); grind
  have hhE : 0 ≤ 5*E := by grind
  have := mul_le_mul_of_nonneg_left relative (mul_nonneg hp hq)
  have := mul_le_mul_of_nonneg_left core (mul_nonneg hp hh)
  have := mul_le_mul_of_nonneg_left allBodies (mul_nonneg hhE hh)
  grind

end PairMotion.Omission
