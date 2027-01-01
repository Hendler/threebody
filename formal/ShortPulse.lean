import Moment

/-!
Closed form for rectangular pulses of normalized half-width 0 ≤ d ≤ 1.
The d = 0 specialization is the instantaneous velocity jump.
-/

namespace PairMotion.FourReadings
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K] [LE K] [LT K] [DecidableLT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

/-- Six times the doubly integrated odd ramp, plus a linear term absorbed
by the unknown drift. The branch at d = 0 uses no division. -/
def response (d x : K) :=
  if x < d then x*(x*x + 3*d*d)/d else 3*x*x + d*d

private theorem rectangular {u d : K} (hd : 0 ≤ d) (hu : d ≤ u) :
    MomentShape (response d) u (d*d) := by
  have outside : ∀ x, d ≤ x → response d x = 3*x*x+d*d := by
    intro x hx
    unfold response
    rw [ite_eq_right (show ¬ x < d by grind)]
  refine ⟨?_, fun x hx => outside x (by grind)⟩
  intro x hx hx'
  by_cases h : d ≤ x
  · rw [outside x h]
    have := mul_nonneg (mul_nonneg hd hd) (sq_nonneg (a := u-x))
    grind
  · have pos : 0 < d := by grind
    let q := 3*x*x+d*d-response d x
    have fact : q*d = (d-x)^2*(d-x) := by
      have := Field.div_mul_cancel (x := x*(x*x+3*d*d)) (show d ≠ 0 by grind)
      unfold q response
      rw [ite_eq_left (show x < d by grind)]
      grind
    have small : q ≤ (d-x)^2 := by
      have := mul_nonneg (sq_nonneg (a := d-x)) hx
      apply Classical.byContradiction
      intro hn
      have := mul_pos (show 0 < q-(d-x)^2 by grind) pos
      grind
    constructor
    · have := mul_nonneg (sq_nonneg (a := d-x)) (show 0 ≤ d-x by grind)
      apply Classical.byContradiction
      intro hn
      have := mul_pos (show 0 < -q by unfold q; grind) pos
      grind
    · have := mul_le_mul_of_nonneg_left small (sq_nonneg (a := u))
      have := tailBound hx (show x ≤ d by grind) hu
      unfold q at *
      grind

/-- Every estimator on the window has worst-case normalized error at least
s = √(3+d²), and the four offsets ±(s−1), ±(s+1) suffice to attain it. -/
theorem shortPulse {d s : K} (hd : 0 ≤ d) (hu : d ≤ 1) (hp : 0 < s)
    (hs : s*s = 3+d*d) : Sharp (response d) (s+1) (s-1) (s+1) s := by
  have lo : d ≤ s-1 := by
    apply Classical.byContradiction
    intro hn
    have := mul_pos (show 0 < d+1-s by grind) (show 0 < d+1+s by grind)
    grind
  have cap := mul_nonneg (show 0 ≤ 1-d by grind) (show 0 ≤ 1+d by grind)
  exact (momentPulse (mul_nonneg hd hd) (by grind) hp hs (rectangular hd lo)).1

end PairMotion.FourReadings
