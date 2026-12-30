import Dependence

/-!
The ordered-field, three-coordinate step. A relation on four vectors has
squared length affine in the one unobserved Gram entry. At an interior
zero it must vanish everywhere, which would make the relation trivial.
-/

namespace PairMotion
open Std Lean.Grind

variable {K : Type}

def dot [CommRing K] (x y : V3 K) : K := x.x*y.x + x.y*y.y + x.z*y.z

structure Four (K : Type) where
  p : V3 K
  q : V3 K
  u : V3 K
  v : V3 K

def key [CommRing K] (s : Four K) := dot s.p s.v

def seen [CommRing K] (s : Four K) :=
  (dot s.p s.p, dot s.p s.q, dot s.q s.q, dot s.u s.u, dot s.u s.v,
   dot s.v s.v, dot s.p s.u, dot s.q s.v, dot s.p s.v + dot s.q s.u)

variable [Field K]

private def lin (s : Four K) (a b c d : K) := combination s.p s.q s.u s.v a b c d

private theorem swapDot (x y : V3 K) : dot x y = dot y x := by
  unfold dot
  grind

private theorem project (s : Four K) (a b c d : K) (w : V3 K) :
    dot (lin s a b c d) w = a*dot s.p w + b*dot s.q w + c*dot s.u w + d*dot s.v w := by
  simp only [lin, combination, dot]
  grind

-- The difference of the two Gram matrices permutes the coefficients,
-- with signs, and scales by the difference in keys.
private theorem rows (x y : Four K) (a b c d : K) (h : seen x = seen y) :
    let X := lin x a b c d
    let Y := lin y a b c d
    let k := key x - key y
    dot X x.p - dot Y y.p = d*k ∧ dot X x.q - dot Y y.q = -c*k ∧
    dot X x.u - dot Y y.u = -b*k ∧ dot X x.v - dot Y y.v = a*k := by
  simp only [seen, Prod.mk.injEq] at h
  intro X Y k
  unfold X Y k key
  simp only [project, swapDot x.q x.p, swapDot x.u x.p, swapDot x.v x.p,
    swapDot x.u x.q, swapDot x.v x.q, swapDot x.v x.u,
    swapDot y.q y.p, swapDot y.u y.p, swapDot y.v y.p,
    swapDot y.u y.q, swapDot y.v y.q, swapDot y.v y.u]
  grind

private def energy (s : Four K) (a b c d : K) :=
  dot (lin s a b c d) (lin s a b c d)

private theorem expand (s : Four K) (a b c d : K) :
    let X := lin s a b c d
    energy s a b c d = a*dot X s.p + b*dot X s.q + c*dot X s.u + d*dot X s.v := by
  intro X
  rw [swapDot X s.p, swapDot X s.q, swapDot X s.u, swapDot X s.v]
  exact project s a b c d X

private theorem slope (x y : Four K) (a b c d : K) (h : seen x = seen y) :
    energy x a b c d - energy y a b c d = 2*(a*d-b*c)*(key x-key y) := by
  have ⟨hp, hq, hu, hv⟩ := rows x y a b c d h
  rw [expand, expand]
  grind

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

private theorem squared (w : V3 K) : 0 ≤ dot w w ∧ (dot w w = 0 → w = ⟨0,0,0⟩) := by
  obtain ⟨x,y,z⟩ := w
  have hx := OrderedRing.sq_nonneg (a := x)
  have hy := OrderedRing.sq_nonneg (a := y)
  have hz := OrderedRing.sq_nonneg (a := z)
  simp only [dot, V3.mk.injEq]
  refine ⟨by grind, fun h => ?_⟩
  have strict (a : K) : a = 0 ∨ 0 < a*a := by
    by_cases ha : a = 0
    · exact .inl ha
    · have := OrderedRing.sq_pos ha
      grind
  have := strict x
  have := strict y
  have := strict z
  grind

private theorem flat {x y z k : K} (h : x < y) (g : y < z)
    (a : 0 ≤ k*(x-y)) (b : 0 ≤ k*(z-y)) : k = 0 := by
  rcases LinearOrder.trichotomy k 0 with e | e | e
  · have := OrderedRing.mul_neg_of_neg_of_pos e (show 0 < z-y by grind)
    grind
  · exact e
  · have := OrderedRing.mul_neg_of_pos_of_neg e (show x-y < 0 by grind)
    grind

private theorem noMiddle (x y z : Four K) (h : seen x = seen y) (g : seen z = seen y)
    (lt : key x < key y) (gt : key y < key z) : False := by
  obtain ⟨a,b,c,d,hn,hy⟩ := dependent y.p y.q y.u y.v
  change lin y a b c d = _ at hy
  have zero (v : V3 K) : dot ⟨0,0,0⟩ v = 0 := by simp only [dot]; grind
  have ey : energy y a b c d = 0 := by rw [energy, hy, zero]
  have ex := slope x y a b c d h
  have ez := slope z y a b c d g
  have nonneg (s : Four K) : 0 ≤ energy s a b c d := (squared _).1
  have k := flat (k := 2*(a*d-b*c)) lt gt
    (by rw [← ex, ey]; have := nonneg x; grind)
    (by rw [← ez, ey]; have := nonneg z; grind)
  have hx := (squared (lin x a b c d)).2 (by change energy x a b c d = 0; grind)
  have eqs := rows x y a b c d h
  simp only [hx, hy, zero] at eqs
  grind

/-- Among any three realizations of the same measurements in three
coordinates, two agree also on the unobserved entry. -/
theorem local_two (x y z : Four K) (h : seen x = seen y) (k : seen x = seen z) :
    key x = key y ∨ key x = key z ∨ key y = key z := by
  have g := h.symm.trans k
  have a := noMiddle x y z h g.symm
  have b := noMiddle z y x g.symm h
  have c := noMiddle y x z h.symm k.symm
  have d := noMiddle z x y k.symm h.symm
  have e := noMiddle x z y k g
  have f := noMiddle y z x g k
  grind

end PairMotion
