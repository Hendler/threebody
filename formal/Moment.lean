import FourReadings

/-!
Short pushes with unknown shape. In normalized time, D is THREE times
the second moment about the measurement center. Q differs from 3 x² + D
by three times the average of (|push time|−x)₊². It is enough to know
the moment and an upper bound on the support.
-/

namespace PairMotion.FourReadings
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

/-- The moment envelope before the first reading, and exact agreement
after it. The integral that maps a pulse to this envelope is external. -/
structure MomentShape (Q : K → K) (u D : K) : Prop where
  early : ∀ x, 0 ≤ x → x ≤ u →
    0 ≤ 3*x*x+D-Q x ∧ u^2*(3*x*x+D-Q x) ≤ D*(u-x)^2
  late : ∀ x, u ≤ x → Q x = 3*x*x + D

/-- Pointwise bound used under the integral. Here 0 ≤ x ≤ t ≤ u. -/
theorem tailBound {u t x : K} (hx : 0 ≤ x) (ht : x ≤ t) (hu : t ≤ u) :
    u^2 * (t-x)^2 ≤ t^2 * (u-x)^2 := by
  have h := mul_nonneg hx (show 0 ≤ u-t by grind)
  have a := mul_nonneg (show 0 ≤ u by grind) (show 0 ≤ t-x by grind)
  have b := mul_nonneg (show 0 ≤ t by grind) (show 0 ≤ u-x by grind)
  have := mul_nonneg h (show 0 ≤ t*(u-x)+u*(t-x) by grind)
  grind

private theorem earlyCap {u D s q x : K} (hu : u = s-1) (hp : 0 < u)
    (hs : s*s = 3+D) (he : s ≤ 2)
    (ht : u^2*q ≤ D*(u-x)^2) : s*q ≤ 2*(u-x)^2 := by
  have h₁ := mul_nonneg (show 0 ≤ 2-s by grind) (show 0 ≤ s*s+1 by
    have := sq_nonneg (a := s)
    grind)
  have h₂ := mul_le_mul_of_nonneg_left ht (show 0 ≤ s by grind)
  have h₃ := mul_nonneg (show 0 ≤ 2*u^2-s*D by grind) (sq_nonneg (a := u-x))
  apply Classical.byContradiction
  intro hn
  have := mul_pos (mul_pos hp hp) (show 0 < s*q-2*(u-x)^2 by grind)
  grind

private theorem inBand {Q : K → K} {D s x : K}
    (shape : MomentShape Q (s-1) D) (hp : 1 < s) (hs : s*s = 3+D)
    (he : s ≤ 2) (hx : 0 ≤ x) (ht : x ≤ s+1) :
    band 2 (wave Q s (-3*(s*s-1)) x) := by
  let q := 3*x*x+D-Q x
  have hi : 2 - wave Q s (-3*(s*s-1)) x = (x-s-1)^2*(x-s+2) + s*q := by
    unfold wave q
    grind
  have lo : 2 + wave Q s (-3*(s*s-1)) x = (s-1-x)^2*(s+2-x) - s*q := by
    unfold wave q
    grind
  have pos := mul_nonneg (sq_nonneg (a := x-s-1)) (show 0 ≤ x-s+2 by grind)
  unfold band
  by_cases h : x ≤ s-1
  · have ⟨hn, hb⟩ := shape.early x hx h
    have hh := earlyCap (q := q) rfl (by grind) hs he hb
    have := mul_nonneg (sq_nonneg (a := s-1-x)) (show 0 ≤ s-x by grind)
    have := mul_nonneg (show 0 ≤ s by grind) hn
    unfold q at *
    grind
  · have hz : q = 0 := by unfold q; rw [shape.late x (by grind)]; grind
    have := mul_nonneg (sq_nonneg (a := s-1-x)) (show 0 ≤ s+2-x by grind)
    grind

theorem momentCertificate {Q : K → K} {D s : K}
    (hd : 0 ≤ D) (hc : D ≤ 1) (hp : 0 < s) (hs : s*s = 3+D)
    (shape : MomentShape Q (s-1) D) :
    Certificate Q (s+1) (s-1) (s+1) s (-3*(s*s-1)) := by
  have low : 1 < s := by
    apply Classical.byContradiction
    intro hn
    have := mul_nonneg (show 0 ≤ 1-s by grind) (show 0 ≤ 1+s by grind)
    grind
  have high : s ≤ 2 := by
    apply Classical.byContradiction
    intro hn
    have := mul_pos (show 0 < s-2 by grind) (show 0 < s+2 by grind)
    grind
  have a := shape.late (s-1) (by grind)
  have b := shape.late (s+1) (by grind)
  refine ⟨by grind, by grind, by grind, hp, ?_, ?_, ?_⟩
  · intro x hx ht
    exact inBand shape low hs high hx ht
  · unfold wave
    rw [a]
    grind
  · unfold wave
    rw [b]
    grind

/-- The estimator may be compiled with ONLY D. The same four readings
are minimax even if a competing estimator knows the entire response Q. -/
theorem momentPulse {Q : K → K} {D s : K}
    (hd : 0 ≤ D) (hc : D ≤ 1) (hp : 0 < s) (hs : s*s = 3+D)
    (shape : MomentShape Q (s-1) D) :
    Sharp Q (s+1) (s-1) (s+1) s ∧
    ∀ y, estimate Q (s-1) (s+1) y =
      estimate (fun x => 3*x*x + D) (s-1) (s+1) y := by
  refine ⟨minimax (momentCertificate hd hc hp hs shape), ?_⟩
  intro y
  unfold estimate cross
  rw [shape.late (s-1) (by grind), shape.late (s+1) (by grind)]

end PairMotion.FourReadings
