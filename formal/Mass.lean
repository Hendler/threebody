import Dependence

/-!
One row stores one Cartesian component of each of the three normalized
sides. Its index can also include the time. A mass triple produces one
row of side accelerations. No derivatives or norms are formalized here.
-/

namespace PairMotion.Mass
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K I : Type} [Field K]

def total (m : V3 K) := m.x+m.y+m.z

def force (m r : V3 K) : V3 K :=
  ⟨m.x*total r-total m*r.x, m.y*total r-total m*r.y, m.z*total r-total m*r.z⟩

/-- Interchange the two arguments and the output changes sign. -/
private theorem exchange {m n r : V3 K} (eq : force m r = force n r) :
    force r ⟨m.x-n.x,m.y-n.y,m.z-n.z⟩ = ⟨0,0,0⟩ := by
  simp only [force,total,V3.mk.injEq] at *
  grind

private theorem recoverMass {m n r : V3 K} (outside : total r ≠ 0)
    (eq : force m r = force n r) (same : total m = total n) : m = n := by
  cases m
  cases n
  simp only [force,same,V3.mk.injEq] at *
  grind

private theorem nullRows {d r s : V3 K} (ht : total d ≠ 0)
    (hr : force r d = ⟨0,0,0⟩) (hs : force s d = ⟨0,0,0⟩) :
    force r s = ⟨0,0,0⟩ := by
  simp only [force,V3.mk.injEq] at *
  have f (a b c : K) (ha : a*total d-total r*c = 0) (hb : b*total d-total s*c = 0) :
      a*total s-total r*b = 0 := by
    have : (a*total s-total r*b)*total d = 0 := by grind
    grind
  exact ⟨f _ _ _ hr.1 hs.1, f _ _ _ hr.2.1 hs.2.1, f _ _ _ hr.2.2 hs.2.2⟩

/-- Two scalar coordinates that do not cancel each other suffice to
determine the entire triple. Without such a pair, the map has a nontrivial
kernel. This holds for any collection of samples, finite or infinite. -/
theorem identifiable (r : I → V3 K) :
    (∀ m n, (∀ i, force m (r i) = force n (r i)) → m = n) ↔
    ∃ i j, force (r i) (r j) ≠ ⟨0,0,0⟩ := by
  constructor
  · intro unique
    apply Classical.byContradiction
    intro none
    by_cases h : ∃ i, total (r i) ≠ 0
    · obtain ⟨i,hi⟩ := h
      have e : r i = ⟨0,0,0⟩ := by
        apply unique
        intro j
        have h₀ : force (r i) (r j) = ⟨0,0,0⟩ := by
          apply Classical.byContradiction
          intro bad
          exact none ⟨i,j,bad⟩
        rw [h₀]
        simp only [force,total,V3.mk.injEq]
        grind
      rw [e] at hi
      unfold total at hi
      grind
    · have e : (⟨1,-1,0⟩ : V3 K) = ⟨0,0,0⟩ := by
        apply unique
        intro i
        have h₀ : total (r i) = 0 := by grind
        simp only [force,total,V3.mk.injEq] at *
        grind
      simp only [V3.mk.injEq] at e
      grind
  · rintro ⟨i,j,h⟩ m n agree
    have same : total m = total n := by
      apply Classical.byContradiction
      intro bad
      apply h
      apply nullRows _ (exchange (agree i)) (exchange (agree j))
      unfold total at *
      grind
    by_cases hi : total (r i) = 0
    · have hj : total (r j) ≠ 0 := by
        intro hj
        apply h
        simp only [force,hi,hj,V3.mk.injEq]
        grind
      exact recoverMass hj (agree j) same
    · exact recoverMass hi (agree i) same

section Error
variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Given the least-squares decomposition, bound the change in one mass.
    z is the change in total mass, a,b,c the centered changes. p and s
    are squared lengths of the transverse and parallel channels.
    budget is the remaining squared acceleration error after the residual.
    Equality is possible when b=c and 2*p*z=3*s*k*a. -/
theorem radiusBound {a b c z k p s budget : K}
    (hp : 0 < p) (hs : 0 < s) (closed : a+b+c = 0)
    (fits : p*z*z+s*(a*a+b*b+c*c) ≤ budget) :
    3*p*s*(k*z+a)^2 ≤ (2*p+3*s*k*k)*budget := by
  have factor : 0 ≤ 2*p+3*s*k*k := by
    have := mul_nonneg (le_of_lt hs) (sq_nonneg (a:=k))
    grind
  have used := mul_le_mul_of_nonneg_left fits factor
  have gap₁ := sq_nonneg (a:=2*p*z-3*s*k*a)
  have gap₂ := mul_nonneg (mul_nonneg factor (le_of_lt hs)) (sq_nonneg (a:=b-c))
  have identity :
      2*(2*p+3*s*k*k)*(p*z*z+s*(a*a+b*b+c*c))-6*p*s*(k*z+a)^2 =
      (2*p*z-3*s*k*a)^2+(2*p+3*s*k*k)*s*(b-c)^2 := by
    rw [show c = -a-b by grind]
    grind
  grind

end Error
end PairMotion.Mass
