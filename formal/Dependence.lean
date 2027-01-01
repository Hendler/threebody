import Std

namespace PairMotion
open Lean.Grind

structure V3 (K : Type) where
  x : K
  y : K
  z : K

variable {K : Type}

def combination [CommRing K] (p q u v : V3 K) (a b c d : K) : V3 K :=
  ⟨a*p.x + b*q.x + c*u.x + d*v.x,
   a*p.y + b*q.y + c*u.y + d*v.y,
   a*p.z + b*q.z + c*u.z + d*v.z⟩

variable [Field K]

private theorem dep1 (x y : K) :
    ∃ b c : K, (b ≠ 0 ∨ c ≠ 0) ∧ b*x + c*y = 0 := by
  by_cases h : x = 0
  · exact ⟨1, 0, Or.inl (by grind), by grind⟩
  · exact ⟨y, -x, Or.inr (by grind), by grind⟩

private theorem nonzero (x y : K) (hx : x ≠ 0) (hy : y ≠ 0) : x*y ≠ 0 := by
  grind

-- Pivot on the first column of the first row. The second row reduces
-- to one equation in two unknowns. Scale the witnesses to avoid division.
private theorem pivot2 (x y z X Y Z : K) (hx : x ≠ 0) :
    ∃ a b c : K, (a ≠ 0 ∨ b ≠ 0 ∨ c ≠ 0) ∧
      a*x + b*y + c*z = 0 ∧ a*X + b*Y + c*Z = 0 := by
  obtain ⟨b, c, hn, h⟩ := dep1 (x*Y - y*X) (x*Z - z*X)
  refine ⟨-(b*y + c*z), x*b, x*c, Or.inr ?_, ?_, ?_⟩
  · exact hn.imp (nonzero _ _ hx) (nonzero _ _ hx)
  · grind
  · grind

private theorem dep2 (x y z X Y Z : K) :
    ∃ a b c : K, (a ≠ 0 ∨ b ≠ 0 ∨ c ≠ 0) ∧
      a*x + b*y + c*z = 0 ∧ a*X + b*Y + c*Z = 0 := by
  by_cases hx : x = 0
  · by_cases hX : X = 0
    · exact ⟨1, 0, 0, Or.inl (by grind), by grind, by grind⟩
    · obtain ⟨a, b, c, hn, h₂, h₁⟩ := pivot2 X Y Z x y z hX
      exact ⟨a, b, c, hn, h₁, h₂⟩
  · exact pivot2 x y z X Y Z hx

-- Eliminate the first unknown and apply the two-row lemma.
private theorem pivot3 (w x y z W X Y Z i j k l : K) (hw : w ≠ 0) :
    ∃ a b c d : K, (a ≠ 0 ∨ b ≠ 0 ∨ c ≠ 0 ∨ d ≠ 0) ∧
      a*w + b*x + c*y + d*z = 0 ∧
      a*W + b*X + c*Y + d*Z = 0 ∧
      a*i + b*j + c*k + d*l = 0 := by
  obtain ⟨b, c, d, hn, h₂, h₃⟩ :=
    dep2 (w*X - x*W) (w*Y - y*W) (w*Z - z*W)
         (w*j - x*i) (w*k - y*i) (w*l - z*i)
  refine ⟨-(b*x + c*y + d*z), w*b, w*c, w*d, Or.inr ?_, ?_, ?_, ?_⟩
  · exact hn.imp (nonzero _ _ hw) (Or.imp (nonzero _ _ hw) (nonzero _ _ hw))
  · grind
  · grind
  · grind

theorem dependent (p q u v : V3 K) :
    ∃ a b c d : K, (a ≠ 0 ∨ b ≠ 0 ∨ c ≠ 0 ∨ d ≠ 0) ∧
      combination p q u v a b c d = ⟨0, 0, 0⟩ := by
  simp only [combination, V3.mk.injEq]
  by_cases hx : p.x = 0
  · by_cases hy : p.y = 0
    · by_cases hz : p.z = 0
      · exact ⟨1, 0, 0, 0, Or.inl (by grind), by grind, by grind, by grind⟩
      · obtain ⟨a, b, c, d, hn, h₃, h₁, h₂⟩ :=
          pivot3 p.z q.z u.z v.z p.x q.x u.x v.x p.y q.y u.y v.y hz
        exact ⟨a, b, c, d, hn, h₁, h₂, h₃⟩
    · obtain ⟨a, b, c, d, hn, h₂, h₁, h₃⟩ :=
        pivot3 p.y q.y u.y v.y p.x q.x u.x v.x p.z q.z u.z v.z hy
      exact ⟨a, b, c, d, hn, h₁, h₂, h₃⟩
  · exact pivot3 p.x q.x u.x v.x p.y q.y u.y v.y p.z q.z u.z v.z hx

end PairMotion
