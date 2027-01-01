import Std

/-!
If three biadditive measurements never take three different values at one
input pair, then two of the measurements coincide on all input pairs.
This lets the four-vector bound apply to any number of labels.
-/

namespace PairMotion

variable {L K : Type} [Add L]

/-- Additive in each label combination separately. -/
def Biadd [Add K] (f : L → L → K) : Prop :=
  (∀ x y z, f (x + y) z = f x z + f y z) ∧
  (∀ x y z, f x (y + z) = f x y + f x z)

-- These three cancellation rules also hold pointwise for rows L → K.
private structure Cancel (K : Type) [Add K] : Prop where
  left {a b c : K} : a + b = a + c → b = c
  right {a b c : K} : a + c = b + c → a = b
  twice {a b c : K} : (a + b) + b = (a + c) + c → b = c

section
variable [Add K] (cancel : Cancel K) (f g h : L → K)
  (hf : ∀ x y, f (x + y) = f x + f y)
  (hg : ∀ x y, g (x + y) = g x + g y)
  (hh : ∀ x y, h (x + y) = h x + h y)
  (ties : ∀ x, f x = g x ∨ f x = h x ∨ g x = h x)

include cancel hf hg hh ties

-- If g,h alone tie at x and f,g alone tie at y, only f,h can tie at
-- x+y. But then all three values at (x+y)+y are different.
private theorem incompatible (x y : L)
    (dx : f x ≠ g x) (tx : g x = h x)
    (ty : f y = g y) (dy : g y ≠ h y) : False := by
  have fg : f (x + y) ≠ g (x + y) := by
    rw [hf, hg, ty]
    exact fun e => dx (cancel.right e)
  have gh : g (x + y) ≠ h (x + y) := by
    rw [hg, hh, tx]
    exact fun e => dy (cancel.left e)
  have fh := ((ties (x + y)).resolve_left fg).resolve_right gh
  rcases ties ((x + y) + y) with e | e | e
  · rw [hf, hg, ty] at e
    exact fg (cancel.right e)
  · rw [hf, hh, fh, ty] at e
    exact dy (cancel.left e)
  · rw [hg, hh, hg, hh, tx] at e
    exact dy (cancel.twice e)

private theorem extend_tie (x : L) (dx : f x ≠ g x) (tx : g x = h x) : g = h := by
  funext y
  by_cases dy : g y = h y
  · exact dy
  rcases ties y with ty | ty | ty
  · exact False.elim (incompatible cancel f g h hf hg hh ties x y dx tx ty dy)
  · have swap : ∀ z, f z = h z ∨ f z = g z ∨ h z = g z := by
      intro z
      rcases ties z with e | e | e
      · exact .inr (.inl e)
      · exact .inl e
      · exact .inr (.inr e.symm)
    exact False.elim (incompatible cancel f h g hf hh hg swap x y
      (fun e => dx (e.trans tx.symm)) tx.symm ty (Ne.symm dy))
  · exact ty

private theorem additive_two : f = g ∨ f = h ∨ g = h := by
  by_cases eq : f = g
  · exact .inl eq
  rw [funext_iff] at eq
  obtain ⟨x, dx⟩ := Classical.not_forall.mp eq
  rcases (ties x).resolve_left dx with tx | tx
  · have swap : ∀ z, g z = f z ∨ g z = h z ∨ f z = h z := by
      intro z
      rcases ties z with e | e | e
      · exact .inl e.symm
      · exact .inr (.inr e)
      · exact .inr (.inl e)
    exact .inr (.inl (extend_tie cancel g f h hg hf hh swap x (Ne.symm dx) tx))
  · exact .inr (.inr (extend_tie cancel f g h hf hg hh ties x dx tx))

end

open Lean.Grind

/-- Apply the additive result first to each row, then to the row-valued maps. -/
theorem global_two [IntModule K] [NoNatZeroDivisors K]
    (f g h : L → L → K) (hf : Biadd f) (hg : Biadd g) (hh : Biadd h)
    (localTwo : ∀ x y, f x y = g x y ∨ f x y = h x y ∨ g x y = h x y) :
    f = g ∨ f = h ∨ g = h := by
  have scalar : Cancel K := {
    left := (AddCommGroup.add_right_inj _ _ _).mp
    right := (AddCommGroup.add_left_inj _).mp
    twice := by
      intro a b c e
      rw [AddCommMonoid.add_assoc, AddCommMonoid.add_assoc] at e
      apply no_nat_zero_divisors 2 b c (by decide)
      rw [NatModule.add_one_nsmul 1, NatModule.add_one_nsmul 1,
          NatModule.one_nsmul, NatModule.one_nsmul]
      exact (AddCommGroup.add_right_inj a _ _).mp e
  }
  letI : Add (L → K) := ⟨fun u v x => u x + v x⟩
  have rows : Cancel (L → K) := {
    left := fun e => funext fun y => scalar.left (congrFun e y)
    right := fun e => funext fun y => scalar.right (congrFun e y)
    twice := fun e => funext fun y => scalar.twice (congrFun e y)
  }
  apply additive_two rows f g h
    (fun x y => funext (hf.1 x y)) (fun x y => funext (hg.1 x y)) (fun x y => funext (hh.1 x y))
  exact fun x => additive_two scalar (f x) (g x) (h x) (hf.2 x) (hg.2 x) (hh.2 x) (localTwo x)

end PairMotion
