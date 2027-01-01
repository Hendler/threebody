import ShortPulse

/-!
Long rectangular pulses. The inner readings occur during the push.
The theorem verifies a candidate schedule from its scalar turning-point
equations. Existence of the positive root is an analytic argument in the note.
-/

namespace PairMotion.FourReadings
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

private def outer (d s m x : K) := s*(3*x*x+d*d)+m*x-x*x*x

private theorem unitCubic {t : K} (ht : 0 ≤ t) (hh : t ≤ 2) :
    band 2 (t^3 - 3*t) := by
  have up := mul_nonneg (show 0 ≤ 2-t by grind) (sq_nonneg (a := t+1))
  have lo := mul_nonneg (show 0 ≤ 2+t by grind) (sq_nonneg (a := t-1))
  unfold band
  grind

-- On [d,b] the derivative factors as 3(b−x)(b+x−2s).
private theorem rising {d b s m : K} (hb : d < b)
    (endSlope : 6*s*b+m = 3*b*b) (startSlope : 0 ≤ 6*s*d+m-3*d*d) :
    ∀ x, d ≤ x → x ≤ b → 0 ≤ 6*s*x+m-3*x*x := by
  have h : 0 ≤ b+d-2*s := by
    apply Classical.byContradiction
    intro hn
    have := mul_pos (show 0 < b-d by grind) (show 0 < 2*s-b-d by grind)
    grind
  intro x lo hi
  have := mul_nonneg (show 0 ≤ b-x by grind) (show 0 ≤ b+x-2*s by grind)
  grind

private theorem monotone {d s m u v : K} (hu : 0 ≤ 6*s*u+m-3*u*u)
    (hv : 0 ≤ 6*s*v+m-3*v*v) (h : u ≤ v) :
    outer d s m u ≤ outer d s m v := by
  have sq := sq_nonneg (a := v-u)
  have := mul_nonneg (show 0 ≤ v-u by grind)
    (show 0 ≤ (6*s*u+m-3*u*u)+(6*s*v+m-3*v*v)+(v-u)^2 by grind)
  unfold outer
  grind

variable [DecidableLT K]

private theorem onPulse {x d q s m : K} (hd : 0 < d) (hs : s = d*(1+q^3))
    (hm : m = -3*q-3*s*d) (hx : x ≤ d) :
    wave (response d) s m x = (q*x)^3 - 3*(q*x) := by
  unfold wave response
  by_cases h : x < d
  · rw [ite_eq_left h]
    have := Field.div_mul_cancel (x := x*(x*x+3*d*d)) (Preorder.ne_of_gt hd)
    grind
  · rw [ite_eq_right h]
    have : x = d := by grind
    grind

private theorem offPulse {x d s m : K} (hx : d ≤ x) :
    wave (response d) s m x = outer d s m x := by
  unfold wave response outer
  rw [ite_eq_right (show ¬ x < d by grind)]

/-- q is the reciprocal of the near offset. The positive root selected
by the long-pulse equation fixes q, s and the far offset b. -/
theorem longPulse {a b d q s : K} (ha : 0 < a) (had : a ≤ d)
    (hb : d < b) (hq : 0 < q) (inv : q*a = 1) (hcap : q*d ≤ 2)
    (hs : s = d*(1+q^3))
    (stationary : 6*s*b + (-3*q-3*s*d) = 3*b*b)
    (peak : s*(3*b*b+d*d)+(-3*q-3*s*d)*b-b*b*b = 2) :
    Sharp (response d) b a b s := by
  let m := -3*q-3*s*d
  have hd : 0 < d := by grind
  have pos := mul_pos hq (mul_pos hq hq)
  have hp := mul_pos hd (show 0 < 1+q^3 by grind)
  have large := mul_le_mul_of_nonneg_left had (show 0 ≤ q by grind)
  have slope : 0 ≤ 6*s*d+m-3*d*d := by
    have := mul_nonneg (show 0 ≤ 3*q by grind)
      (mul_nonneg (show 0 ≤ q*d-1 by grind) (show 0 ≤ q*d+1 by grind))
    unfold m
    grind
  have mono := rising hb stationary slope
  have small (x : K) (hx : 0 ≤ x) (ht : x ≤ d) :
      band 2 (wave (response d) s m x) := by
    rw [onPulse hd hs rfl ht]
    apply unitCubic (mul_nonneg (by grind) hx)
    exact le_trans (mul_le_mul_of_nonneg_left ht (by grind)) hcap
  have top : outer d s m b = 2 := peak
  apply minimax (m := m)
  refine ⟨ha, by grind, by grind, by grind, ?_, ?_, ?_⟩
  · intro x hx ht
    by_cases h : x ≤ d
    · exact small x hx h
    have hx' : d ≤ x := by grind
    have base := small d (by grind) (by grind)
    rw [offPulse (show d ≤ d by grind)] at base
    have lo := monotone (d := d) slope (mono x hx' ht) hx'
    have hi := monotone (d := d) (mono x hx' ht) (mono b (by grind) (by grind)) ht
    rw [offPulse hx']
    unfold band at *
    grind
  · rw [onPulse hd hs rfl had, inv]
    grind
  · rw [offPulse (show d ≤ b by grind)]
    exact top

end PairMotion.FourReadings
