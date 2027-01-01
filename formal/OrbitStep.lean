import Std

/-! Algebra of the shifted Numerov step, one coordinate at a time.
The oscillator recurrence and scalar weight relation are hypotheses.
No floating-point or convergence estimates are assumed or proved here. -/
namespace PairMotion.OrbitStep
open Std Lean.Grind
variable {K : Type} [Field K]

/-- Three consecutive acceleration samples, oldest first. -/
def predict (c u v w : K) : K := u + (1 + 2*c)*(w - v)

/-- The prediction error is the difference of two oscillator residuals.
It vanishes even if the recurrence has a constant additive forcing. -/
theorem residual (c u v w t : K) :
    t - predict c u v w = (t + v - 2*c*w) - (w + u - 2*c*v) := by
  unfold predict
  grind

/-- Predict the next sample of a harmonic sequence exactly. -/
theorem harmonic {c u v w t : K} (left : w + u = 2*c*v)
    (right : t + v = 2*c*w) : predict c u v w = t := by
  have := residual c u v w t
  grind

/-- A common offset of the samples changes the answer by that offset. -/
theorem offset (c u v w d : K) :
    predict c (u+d) (v+d) (w+d) = predict c u v w + d := by
  unfold predict
  grind

/-- Shift a position using its acceleration. -/
def shift (b x a : K) : K := x - b*a

/-- For an oscillator with acceleration −k x, the prescribed weight
makes the second difference of the shifted samples exactly h² a. -/
theorem shiftedStep {c b h k x y z : K}
    (osc : z + x = 2*c*y) (weight : 2*(1-c)*(1+b*k) = h^2*k) :
    2*shift b y (-k*y) - shift b x (-k*x) + h^2*(-k*y) =
      shift b z (-k*z) := by
  have scaled := congrArg (fun q : K => q*y) weight
  have scaledOsc := congrArg (fun q : K => q*(1+b*k)) osc
  unfold shift
  grind

/-- Advance the shifted position and reconstruct using predicted
acceleration. Given the preceding harmonic samples this returns the
exact next position without solving an implicit force equation. -/
theorem reconstruct {c b h k u v w t : K}
    (left : w + u = 2*c*v) (right : t + v = 2*c*w)
    (weight : 2*(1-c)*(1+b*k) = h^2*k) :
    2*shift b w (-k*w) - shift b v (-k*v) + h^2*(-k*w) +
      b*predict c (-k*u) (-k*v) (-k*w) = t := by
  have acc : predict c (-k*u) (-k*v) (-k*w) = -k*t := by
    apply harmonic
    · have := congrArg (fun q : K => -k*q) left
      grind
    · have := congrArg (fun q : K => -k*q) right
      grind
  rw [shiftedStep right weight, acc]
  unfold shift
  grind

/-- Multiply the h^5 coefficient in the vertical launch error by 720.
Here k is the squared spin and L the squared frequency of the normal mode. -/
theorem launchDefect (k L : K) :
    6*k^2 - 5*k*(k-L) - 6*L^2 = (k-L)*(k+6*L) := by grind

end PairMotion.OrbitStep
