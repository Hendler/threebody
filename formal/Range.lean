import Std

/-!
Each row contains two reported absolute errors in the same units. Each one
can change by at most b, independently, and must remain nonnegative.
Count strict wins for the first model. Ties never count.
-/

namespace PairMotion.Range
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K]
    [IsLinearOrder K] [OrderedRing K] [DecidableLT K]

def compatible (b : K) : List (K × K) → List (K × K) → Prop
  | [], [] => True
  | x :: xs, y :: ys =>
    (0 ≤ y.1 ∧ x.1 - b ≤ y.1 ∧ y.1 ≤ x.1 + b) ∧
    (0 ≤ y.2 ∧ x.2 - b ≤ y.2 ∧ y.2 ≤ x.2 + b) ∧ compatible b xs ys
  | _, _ => False

def count {A : Type} [Add A] [Mul A] [OfNat A 2] [LT A] [DecidableLT A]
    (b : A) (rows : List (A × A)) : Nat :=
  rows.countP fun r => decide (r.1 + 2*b < r.2)

omit [LE K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
private theorem count_cons (b : K) (x : K × K) (xs : List (K × K)) :
    count b (x :: xs) = count b xs + if x.1 + 2*b < x.2 then 1 else 0 := by
  simp [count, List.countP_cons]

/-- The exact minimum over all admissible changes is the number of gaps
strictly exceeding twice the allowance. The second clause constructs a
single set of changed errors attaining the minimum on the entire record. -/
theorem worstCount {b : K} (radius : 0 ≤ b) (xs : List (K × K))
    (valid : ∀ x ∈ xs, 0 ≤ x.1 ∧ 0 ≤ x.2) :
    (∀ ys, compatible b xs ys → count b xs ≤ count 0 ys) ∧
    (∃ ys, compatible b xs ys ∧ count 0 ys = count b xs) := by
  induction xs with
  | nil =>
    exact ⟨fun _ _ => Nat.zero_le _, ⟨[], trivial, rfl⟩⟩
  | cons x xs ih =>
    obtain ⟨h₁,h₂⟩ := valid x (by simp)
    obtain ⟨lower, ys, allowed, attained⟩ := ih (fun r h => valid r (by simp [h]))
    constructor
    · rintro (⟨⟩ | ⟨y,zs⟩) h
      · exact False.elim h
      obtain ⟨hj,ht,tail⟩ := h
      have := lower zs tail
      rw [count_cons, count_cons]
      split <;> split <;> grind
    · let t := if x.2 < b then 0 else x.2 - b
      refine ⟨(x.1 + b, t) :: ys, ?_, ?_⟩
      · exact ⟨by grind, by dsimp [t]; split <;> grind, allowed⟩
      · rw [count_cons, count_cons, attained]
        dsimp [t]
        split <;> grind

def distance (a b : K) : K :=
  if a < b then b - a else a - b

/-- A bound on the change of a predicted range holds for the change in
absolute miss against every common reading. It is sharp, since the reading
can equal either prediction. This does not bound the miss itself. -/
theorem rangeSwap (a b allowance : K) :
    (∀ reading : K,
      distance (distance a reading) (distance b reading) ≤ allowance) ↔
    distance a b ≤ allowance := by
  constructor
  · intro h
    specialize h a
    unfold distance at *
    grind
  · intro h reading
    unfold distance at *
    grind

end PairMotion.Range
