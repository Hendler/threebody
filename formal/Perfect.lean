import FourReadings

/-!
Perfect observations during a finite push. Even with the whole exact
angular acceleration history, the Lipschitz residual permits opposite
rates of magnitude M δ / k. In the physical example both angle histories
are a constant right angle, with equal distances throughout.
-/

namespace PairMotion.Perfect
open Std Lean.Grind Lean.Grind.OrderedRing
open FourReadings (band)

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

/-- On the push interval subtract the ramp k*w*(1 + t/δ) from the
measured angular acceleration. Multiply through by δ > 0. -/
def compatible (k δ M w : K) (f : K → K) :=
  ∀ x y, -δ ≤ x → x ≤ y → y ≤ δ →
    band (M*δ*(y-x)) (δ*(f y - f x) - k*w*(y-x))

def estimate (k δ : K) (f : K → K) := (f δ - f (-δ))/(2*k)

theorem minimax {k δ M : K} (hk : 0 < k) (hd : 0 < δ) (hm : 0 < M) :
    (∀ f w, compatible k δ M w f → band (M*δ/k) (estimate k δ f - w)) ∧
    (∀ alg : (K → K) → K, ∃ f w, compatible k δ M w f ∧
      (M*δ/k ≤ alg f - w ∨ M*δ/k ≤ w - alg f)) := by
  have cap : M*δ/k*k = M*δ := Field.div_mul_cancel (Preorder.ne_of_gt hk)
  constructor
  · intro f w h
    have h₀ := h (-δ) δ (by grind) (by grind) (by grind)
    have he : estimate k δ f*(2*k) = f δ - f (-δ) := Field.div_mul_cancel (by grind)
    have hp := mul_pos (show 0 < 2*k by grind) hd
    have lhs : M*δ*(δ - -δ) = 2*k*δ*(M*δ/k) := by grind
    have rhs : δ*(f δ - f (-δ)) - k*w*(δ - -δ) =
        2*k*δ*(estimate k δ f - w) := by grind
    rw [lhs,rhs] at h₀
    unfold band at *
    constructor
    · apply Classical.byContradiction
      intro hn
      have := mul_pos hp (show 0 < -(M*δ/k) - (estimate k δ f - w) by grind)
      grind
    · apply Classical.byContradiction
      intro hn
      have := mul_pos hp (show 0 < estimate k δ f - w - M*δ/k by grind)
      grind
  · intro alg
    let f : K → K := fun _ => 0
    have both : compatible k δ M (M*δ/k) f ∧ compatible k δ M (-(M*δ/k)) f := by
      have pos (x y : K) (le : x ≤ y) : 0 ≤ M*δ*(y-x) :=
        mul_nonneg (Preorder.le_of_lt (mul_pos hm hd)) (show 0 ≤ y-x by grind)
      have a : k*(M*δ/k) = M*δ := by grind
      have b : k*(-(M*δ/k)) = -(M*δ) := by grind
      constructor
      · intro x y h₁ h₂ h₃
        have := pos x y h₂
        rw [a]
        simp only [band, f]
        grind
      · intro x y h₁ h₂ h₃
        have := pos x y h₂
        rw [b]
        simp only [band, f]
        grind
    by_cases h : alg f ≤ 0
    · exact ⟨f, M*δ/k, both.1, .inr (by grind)⟩
    · exact ⟨f, -(M*δ/k), both.2, .inl (by grind)⟩

end PairMotion.Perfect
