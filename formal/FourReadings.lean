import Std

/-!
A minimax certificate for estimating signed spin from a known radial pulse.
Time is scaled by h = (3ε/M)^(1/3), angles by ε and the rate by M h/k.
Use the odd contrast y(x) − y(−x). A level or any even drift drops out.

The analytic implication from a Lipschitz bound on residual angular
acceleration to the finite condition below is given in docs/four-readings.md.
-/

namespace PairMotion.FourReadings
open Std Lean.Grind Lean.Grind.OrderedRing

/-- The two sensor readings at +x and −x, respectively. -/
abbrev Record (K : Type) := K → K × K

structure Signal (K : Type) where
  rate : K
  drift : K
  rem : K → K

variable {K : Type} [Field K]

def contrast (y : Record K) (x : K) := (y x).1 - (y x).2

def cross (a b : K) (f : K → K) := a*f b - b*f a

/-- The only samples used are those at ±a and ±b. -/
def estimate (Q : K → K) (a b : K) (y : Record K) :=
  cross a b (contrast y) / cross a b Q

def wave (Q : K → K) (s m x : K) := s*Q x + m*x - x*x*x

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

def band (b x : K) : Prop := -b ≤ x ∧ x ≤ b

def regular (T : K) (q : K → K) :=
  q 0 = 0 ∧ ∀ x y, 0 ≤ x → x ≤ y → y ≤ T → band (y-x) (q y - q x)

/-- A 1-Lipschitz remainder and at most two units of combined error in
each contrast. This includes every pair of sensors within one unit each. -/
def compatible (Q : K → K) (T : K) (f : Signal K) (y : Record K) : Prop :=
  regular T f.rem ∧ ∀ x, 0 ≤ x → x ≤ T →
    band 2 (contrast y x - (f.rate*Q x + f.drift*x + x*x*f.rem x))

/-- Upper bound for this four-reading formula, matching lower bound for
every rule, even one with access to the entire record on the window. -/
def Sharp (Q : K → K) (T a b s : K) : Prop :=
  (∀ f y, compatible Q T f y → band s (estimate Q a b y - f.rate)) ∧
  (∀ alg : Record K → K, ∃ f y, compatible Q T f y ∧
    (s ≤ alg y - f.rate ∨ s ≤ f.rate - alg y))

/-- A feasible contrast that touches opposite walls at the two offsets. -/
structure Certificate (Q : K → K) (T a b s m : K) : Prop where
  near : 0 < a
  later : a < b
  inside : b ≤ T
  positive : 0 < s
  bounded : ∀ x, 0 ≤ x → x ≤ T → band 2 (wave Q s m x)
  trough : wave Q s m a = -2
  peak : wave Q s m b = 2

private theorem scale {a b x : K} (ha : 0 ≤ a) (hx : band b x) :
    band (a*b) (a*x) := by
  have h₁ := mul_le_mul_of_nonneg_left hx.1 ha
  have h₂ := mul_le_mul_of_nonneg_left hx.2 ha
  unfold band
  grind

private theorem variation {T a b : K} {q : K → K} (ha : 0 < a) (hb : a < b)
    (ht : b ≤ T) (hq : regular T q) :
    band (b*b-a*a) (b*q b - a*q a) := by
  have h₁ := scale (a := b) (by grind) (hq.2 a b (by grind) (by grind) ht)
  have h₂ := scale (a := b-a) (by grind) (hq.2 0 a (by grind) (by grind) (by grind))
  rw [hq.1] at h₂
  unfold band at *
  grind

def budget (a b : K) := 2*(a+b) + a*b*(b*b-a*a)

private theorem numerator {T a b : K} {Q : K → K} {f : Signal K} {y : Record K}
    (ha : 0 < a) (hb : a < b) (ht : b ≤ T) (h : compatible Q T f y) :
    band (budget a b) (cross a b (contrast y) - f.rate * cross a b Q) := by
  have left := scale (a := b) (by grind) (h.2 a (by grind) (by grind))
  have right := scale (a := a) (by grind) (h.2 b (by grind) ht)
  have rem := scale (mul_nonneg (show 0 ≤ a by grind) (show 0 ≤ b by grind))
    (variation ha hb ht h.1)
  unfold band at *
  unfold cross budget
  grind

private theorem positiveBudget {a b : K} (ha : 0 < a) (hb : a < b) :
    0 < budget a b := by
  have h := mul_pos (mul_pos ha (show 0 < b by grind))
    (mul_pos (show 0 < b-a by grind) (show 0 < b+a by grind))
  unfold budget
  grind

variable {Q : K → K} {T a b s m : K}

theorem upper (cert : Certificate Q T a b s m) (f : Signal K) (y : Record K)
    (h : compatible Q T f y) : band s (estimate Q a b y - f.rate) := by
  have hw : s*cross a b Q = budget a b := by
    have p := cert.peak
    have n := cert.trough
    unfold wave at p n
    unfold cross budget
    grind
  have hd : 0 < cross a b Q := by
    have ht := positiveBudget cert.near cert.later
    have hp := cert.positive
    by_cases hc : 0 < cross a b Q
    · exact hc
    · have := mul_nonneg (show 0 ≤ s by grind) (show 0 ≤ -(cross a b Q) by grind)
      grind
  have hn := numerator cert.near cert.later cert.inside h
  have he : estimate Q a b y * cross a b Q = cross a b (contrast y) :=
    Field.div_mul_cancel (Preorder.ne_of_gt hd)
  unfold band at *
  constructor
  · apply Classical.byContradiction
    intro hg
    have := mul_pos (show 0 < -s - (estimate Q a b y - f.rate) by grind) hd
    grind
  · apply Classical.byContradiction
    intro hg
    have := mul_pos (show 0 < (estimate Q a b y - f.rate) - s by grind) hd
    grind

theorem lower (cert : Certificate Q T a b s m) (alg : Record K → K) :
    ∃ f y, compatible Q T f y ∧ (s ≤ alg y - f.rate ∨ s ≤ f.rate - alg y) := by
  let y : Record K := fun _ => (0,0)
  let hi : Signal K := ⟨s, m, fun x => -x⟩
  let lo : Signal K := ⟨-s, -m, fun x => x⟩
  have both : compatible Q T hi y ∧ compatible Q T lo y := by
    simp only [compatible, regular, hi, lo, contrast, y, band]
    have aux := cert.bounded
    unfold band wave at aux
    grind
  by_cases h : alg y ≤ 0
  · exact ⟨hi, y, both.1, .inr (by dsimp [hi]; grind)⟩
  · exact ⟨lo, y, both.2, .inl (by dsimp [lo]; grind)⟩

theorem minimax (cert : Certificate Q T a b s m) : Sharp Q T a b s :=
  ⟨upper cert, lower cert⟩

end PairMotion.FourReadings
