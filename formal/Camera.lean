import Std

/-!
A camera at 110 frames per time unit. See docs/camera.md for units,
the piecewise cubic interpretation and the six-frame kernel integral.
Time in frames is x = 110 t. Index i in 0..10 means x = i−5.
All lower-bound calculations use exact integers. No optimizer is trusted.
-/

namespace PairMotion.Camera
open Std Lean.Grind Lean.Grind.OrderedRing

/-- The first three samples in units of Δ² / 44000000, followed by
20 half-frame values of the residual third derivative in scaled units. -/
structure Witness where
  a : Int
  b : Int
  c : Int
  jerk : List Int

def valid (r : Witness) : Prop :=
  r.a.natAbs ≤ 44000000 ∧ r.b.natAbs ≤ 44000000 ∧ r.c.natAbs ≤ 44000000 ∧
  r.jerk.length = 20 ∧ r.jerk.all (fun j => decide (j.natAbs ≤ 900000)) = true

instance (r : Witness) : Decidable (valid r) := by unfold valid; infer_instance

/-- The third forward difference integrates the jerk with weights
(1,7,16,16,7,1)/48. The unit impulse contributes to two adjacent differences. -/
def change (r : Witness) (i : Nat) : Int :=
  let w := fun j => r.jerk[2*i+j]?.getD 0
  w 0 + 7*w 1 + 16*w 2 + 16*w 3 + 7*w 4 + w 5 +
    (if i = 3 ∨ i = 4 then 44000000 else 0)

def readings (r : Witness) : List Int :=
  (List.range 8).foldl (fun ys i =>
    ys ++ [ys[i]?.getD 0 + 3*(ys[i+2]?.getD 0 - ys[i+1]?.getD 0) + change r i])
    [r.a, r.b, r.c]

/-- Except possibly at the indices in holes, the displacement is
within one microradian of a common flat record. -/
def pattern (r : Witness) (holes : List Nat) : Prop :=
  valid r ∧ (readings r).length = 11 ∧
  ∀ i : Fin 11, i.val ∈ holes ∨ ((readings r)[i.val]?.getD 0).natAbs ≤ 532400

instance (r : Witness) (holes : List Nat) : Decidable (pattern r holes) := by
  unfold pattern
  infer_instance

-- Five explicit examples. The reflected positive-rate example is −f(−x).
def A : Witness := ⟨511069, -511069, 511069,
  [863940,863940,341760,-863940,-501304,863940,693734,-863940,-863940,-863940,
   -863940,-863940,-858151,-303938,863940,863940,-451247,-863940,863940,863940]⟩
def B : Witness := ⟨395923, -395923, 395923,
  [669291,669291,173251,-669291,-179195,669291,72418,-669291,-669291,-669291,
   -669291,-669291,-669291,-669291,-33404,669291,669291,-427411,-669291,-669291]⟩
def C : Witness := ⟨-341630, 341630, -341630,
  [-577511,-577511,-361296,577511,577511,-148889,-577511,-577511,-577511,-577511,
   -577511,-577511,-577511,-577511,-148889,577511,577511,-361296,-577511,-577511]⟩
def D : Witness := ⟨-530984, 530984, 7819673,
  [-897606,-897606,-897606,-469024,897606,897606,200995,-897606,-897606,-897606,
   -897606,-897606,-897606,-640164,897606,897606,897606,897606,897606,897606]⟩
def E : Witness := ⟨-37899785, -21519005, 532137,
  [-899556,-899556,-899556,-899556,899556,899556,650598,-899556,-899556,-899556,
   -899556,-899556,-899556,-899556,-899556,-899556,-899556,-899556,-899556,-899556]⟩

private theorem aOK : pattern A [7] := by decide +kernel
private theorem bOK : pattern B [5,6] := by decide +kernel
private theorem cOK : pattern C [4,6] := by decide +kernel
private theorem dOK : pattern D [2,8,9] := by decide +kernel
private theorem eOK : pattern E [0,1,8,9,10] := by decide +kernel

def count (seen : Nat → Nat) :=
  seen 0 + seen 1 + seen 2 + seen 3 + seen 4 + seen 5 +
  seen 6 + seen 7 + seen 8 + seen 9 + seen 10

def source (back : Bool) (i : Nat) := if back then 10-i else i

def ambiguous (seen : Nat → Nat) : Prop :=
  ∃ r back, valid r ∧ (readings r).length = 11 ∧
    ∀ i : Fin 11, 0 < seen (source back i.val) →
      ((readings r)[i.val]?.getD 0).natAbs ≤ 532400

private theorem miss {seen : Nat → Nat} {r : Witness} {holes : List Nat}
    (h : pattern r holes) (back : Bool)
    (absent : ∀ i ∈ holes, seen (source back i) = 0) : ambiguous seen := by
  refine ⟨r, back, h.1, h.2.1, ?_⟩
  intro i hi
  rcases h.2.2 i with left | right
  · rw [absent i.val left] at hi
    omega
  · exact right

/-- Any multiset of at most five of the eleven frames admits one of
the displayed witnesses, possibly reflected. This includes the queries
of an adaptive deterministic sampler on the common flat record. -/
theorem fiveBlind (seen : Nat → Nat) (budget : count seen ≤ 5) : ambiguous seen := by
  by_cases h₇ : seen 7 = 0
  · apply miss aOK false
    simp [source, h₇]
  by_cases h₃ : seen 3 = 0
  · apply miss aOK true
    simp [source, h₃]
  by_cases b : seen 5 + seen 6 = 0
  · apply miss bOK false
    simp [source]
    omega
  by_cases b' : seen 5 + seen 4 = 0
  · apply miss bOK true
    simp [source]
    omega
  by_cases c : seen 4 + seen 6 = 0
  · apply miss cOK false
    simp [source]
    omega
  by_cases d : seen 2 + seen 8 + seen 9 = 0
  · apply miss dOK false
    simp [source]
    omega
  by_cases d' : seen 8 + seen 2 + seen 1 = 0
  · apply miss dOK true
    simp [source]
    omega
  by_cases e : seen 0 + seen 1 + seen 8 + seen 9 + seen 10 = 0
  · apply miss eOK false
    simp [source]
    omega
  by_cases e' : seen 10 + seen 9 + seen 2 + seen 1 + seen 0 = 0
  · apply miss eOK true
    simp [source]
    omega
  unfold count at budget
  omega

section Six
variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K]
  [OrderedRing K]

/-- Each z is the noisy difference (angle at +jΔ minus angle at −jΔ)
divided by Δ². The kernel estimate in the note gives the residual cap.
The unknown initial slope cancels. -/
theorem sixSigns {z₁ z₂ z₃ d w r₁ r₂ r₃ n₁ n₂ n₃ : K}
    (h₁ : z₁ = d+w+r₁+n₁) (h₂ : z₂ = 2*d+4*w+r₂+n₂)
    (h₃ : z₃ = 3*d+9*w+r₃+n₃)
    (noise₁ : -121 ≤ 5000*n₁ ∧ 5000*n₁ ≤ 121)
    (noise₂ : -121 ≤ 5000*n₂ ∧ 5000*n₂ ≤ 121)
    (noise₃ : -121 ≤ 5000*n₃ ∧ 5000*n₃ ≤ 121)
    (cap : -621 ≤ 55*(-15*r₁+9*r₂-r₃) ∧ 55*(-15*r₁+9*r₂-r₃) ≤ 621) :
    let score := -15*z₁+9*z₂-z₃;
    -12 < score-12*w ∧ score-12*w < 12 ∧
    (w = 1 → 0 < score) ∧ (w = -1 → score < 0) := by
  dsimp
  grind

end Six
end PairMotion.Camera
