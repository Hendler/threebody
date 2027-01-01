import Std

/-!
Algebraic certificates for forecast error bounds. The differential equations,
the Lipschitz estimate and the availability of the two histories are external
assumptions. The upper bound also takes the integrated deviation estimate
and the distance triangle inequality as hypotheses.
-/

namespace PairMotion
open Lean.Grind
open Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- Constant acceleration chosen to exhaust the budget at the horizon. -/
def forecastAcceleration (A γ L T : K) : K :=
  A / (1 + γ*T + L*T*T/2)

/-- Displacement from rest at constant acceleration. -/
def displacement (c t : K) : K := c*t*t/2

private theorem budgetAtHorizon {A γ L T : K} (h : 1 + γ*T + L*T*T/2 ≠ 0) :
    let c := forecastAcceleration A γ L T
    c + γ*c*T + L*displacement c T = A := by
  intro c
  calc
    _ = c * (1 + γ*T + L*T*T/2) := by
      unfold displacement
      simp only [Field.div_eq_mul_inv]
      grind
    _ = A := Field.div_mul_cancel h

variable [LE K] [LT K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

private theorem halfPositive {x : K} (h : 0 < x) : 0 < x/2 := by
  rw [Field.div_eq_mul_inv]
  exact mul_pos h (Field.IsOrdered.inv_pos_iff.mpr (by grind))

private theorem halfNonnegative {x : K} (h : 0 ≤ x) : 0 ≤ x/2 := by
  rw [Field.div_eq_mul_inv]
  exact mul_nonneg h (Field.IsOrdered.inv_nonneg_iff.mpr (by grind))

private theorem displacementMonotone {c t T : K} (hc : 0 ≤ c) (ht : 0 ≤ t)
    (h : t ≤ T) : displacement c t ≤ displacement c T := by
  have h₁ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h hc) ht
  have h₂ := mul_le_mul_of_nonneg_left h (mul_nonneg hc (Std.le_trans ht h))
  unfold displacement
  rw [Field.div_eq_mul_inv, Field.div_eq_mul_inv]
  exact mul_le_mul_of_nonneg_right (Std.le_trans h₁ h₂)
    (Field.IsOrdered.inv_nonneg_iff.mpr (by grind))

/-- Both candidate distances are valid and every common point prediction
misses at least one by at least twice the displacement. -/
theorem twoWorldError {r d : K} (hr : 0 < r) (hd : 2*r ≤ d) :
    0 ≤ d - 2*r ∧ 0 ≤ d + 2*r ∧
      ∀ p : K, 2*r ≤ p - (d - 2*r) ∨ 2*r ≤ (d + 2*r) - p := by
  grind

/-- For a positive horizon and budget with nonnegative drag and force
Lipschitz bound, the quadratic displacement is admissible throughout.
At that horizon, two possible distances give a positive error floor. -/
theorem forecastFloor {A γ L T : K} (hA : 0 < A) (hγ : 0 ≤ γ) (hL : 0 ≤ L)
    (hT : 0 < T) :
    let c := forecastAcceleration A γ L T
    let R := displacement c
    0 < c ∧ 0 < R T ∧
    (∀ t : K, 0 ≤ t → t ≤ T →
      0 ≤ R t ∧ R t ≤ R T ∧ c + γ*c*t + L*R t ≤ A) ∧
    (∀ d : K, 2*R T ≤ d → 0 ≤ d - 2*R T ∧ 0 ≤ d + 2*R T ∧
      ∀ p : K, 2*R T ≤ p - (d - 2*R T) ∨ 2*R T ≤ (d + 2*R T) - p) := by
  intro c R
  have hT₀ := Preorder.le_of_lt hT
  have hden : 0 < 1 + γ*T + L*T*T/2 := by
    have hdrag := mul_nonneg hγ hT₀
    have hforce := halfNonnegative (mul_nonneg (mul_nonneg hL hT₀) hT₀)
    grind
  have hc : 0 < c := by
    unfold c forecastAcceleration
    rw [Field.div_eq_mul_inv]
    exact mul_pos hA (Field.IsOrdered.inv_pos_iff.mpr hden)
  have hR : 0 < R T := halfPositive (mul_pos (mul_pos hc hT) hT)
  refine ⟨hc, hR, ?_, fun _ hd => twoWorldError hR hd⟩
  intro t ht h
  have hc₀ := Preorder.le_of_lt hc
  have hmono : R t ≤ R T := displacementMonotone hc₀ ht h
  refine ⟨halfNonnegative (mul_nonneg (mul_nonneg hc₀ ht) ht), hmono, ?_⟩
  have hdrag := mul_le_mul_of_nonneg_left h (mul_nonneg hγ hc₀)
  have hforce := mul_le_mul_of_nonneg_left hmono hL
  have hend : c + γ*c*T + L*R T = A := budgetAtHorizon (Preorder.ne_of_gt hden)
  grind

/-- Given a uniform deviation bound E for each body relative to a reference
trajectory, solve the assumed integral inequality for the error in one
pair distance. This requires a positive denominator. -/
theorem forecastCeiling {A L T E error : K} (_hE : 0 ≤ E)
    (hdev : E ≤ (A + L*E)*T^2/2) (hdist : error ≤ 2*E) (hsmall : L*T^2/2 < 1) :
    error ≤ A*T^2/(1 - L*T^2/2) := by
  have hden : 0 < 1 - L*T^2/2 := by grind
  apply Std.le_trans hdist
  rw [Field.div_eq_mul_inv]
  apply (Field.IsOrdered.le_mul_inv_iff_mul_le _ _ hden).mpr
  have h := mul_le_mul_of_nonneg_right hdev (show (0 : K) ≤ 2 by grind)
  rw [Field.div_mul_cancel (by grind)] at h
  grind

end PairMotion
