import Moment

/-!
The one-bit experiment. If a positive speed R is known in advance and
only its sign is missing, a certificate gives an exact distinguishability
threshold. In particular the equality case cannot be decided.
-/

namespace PairMotion.FourReadings
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

/-- One rule, acting on the observations alone, must work at both signs. -/
def Resolves (Q : K → K) (T R : K) : Prop :=
  ∃ positive : Record K → Prop, ∀ f y, compatible Q T f y →
    (f.rate = R → positive y) ∧ (f.rate = -R → ¬positive y)

private theorem contract {c x b : K} (hc : band 1 c) (hx : band b x) :
    band b (c*x) := by
  unfold band at *
  have a := mul_nonneg (show 0 ≤ 1+c by grind) (show 0 ≤ b+x by grind)
  have b₁ := mul_nonneg (show 0 ≤ 1-c by grind) (show 0 ≤ b-x by grind)
  have d := mul_nonneg (show 0 ≤ 1+c by grind) (show 0 ≤ b-x by grind)
  have e := mul_nonneg (show 0 ≤ 1-c by grind) (show 0 ≤ b+x by grind)
  grind

private theorem scaled {Q : K → K} {T a b s m c : K}
    (cert : Certificate Q T a b s m) (hc : band 1 c) :
    compatible Q T ⟨c*s,c*m,fun x => -c*x⟩ (fun _ => (0,0)) := by
  constructor
  · constructor
    · grind
    · intro x y hx hy ht
      have := contract hc (show band (y-x) (x-y) by unfold band; grind)
      unfold band at *
      grind
  · intro x hx ht
    have := contract hc (cert.bounded x hx ht)
    unfold contrast
    unfold band wave at *
    grind

theorem direction {Q : K → K} {T a b s m R : K}
    (cert : Certificate Q T a b s m) (hr : 0 < R) :
    Resolves Q T R ↔ s < R := by
  constructor
  · rintro ⟨positive, h⟩
    apply Classical.byContradiction
    intro hn
    have hs := cert.positive
    let c := R/s
    have eq : c*s = R := Field.div_mul_cancel (Preorder.ne_of_gt hs)
    have hlo : 0 ≤ c := by
      apply Classical.byContradiction
      intro hneg
      have := mul_pos (show 0 < -c by grind) hs
      grind
    have hhi : c ≤ 1 := by
      apply Classical.byContradiction
      intro hbig
      have := mul_pos (show 0 < c-1 by grind) hs
      grind
    have plus := (h _ _ (scaled cert (show band 1 c by unfold band; grind))).1 eq
    have minus := (h _ _ (scaled cert (show band 1 (-c) by unfold band; grind))).2
    exact minus (by change -c*s = -R; grind) plus
  · intro h
    refine ⟨fun y => 0 < estimate Q a b y, ?_⟩
    intro f y ok
    have := upper cert f y ok
    unfold band at *
    grind

/-- A full-record sign test for the whole moment-envelope class. -/
theorem momentDirection {Q : K → K} {D s R : K}
    (hd : 0 ≤ D) (hc : D ≤ 1) (hp : 0 < s) (hs : s*s = 3+D)
    (shape : MomentShape Q (s-1) D) (hr : 0 < R) :
    Resolves Q (s+1) R ↔ s < R :=
  direction (momentCertificate hd hc hp hs shape) hr

end PairMotion.FourReadings
