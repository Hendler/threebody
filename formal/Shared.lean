import Std

/-!
One constant acceleration for a ball of receivers. Set the source at
the origin, the ball center at (1,0,0), and the radius to r < 1.
Use outward force (negate both vectors for gravity). Write k = 1 + r².
The proposed shared acceleration in these units is (a,b,c) / k.
No assumption that it points along the axis is made in the lower bound.
-/

namespace PairMotion.Shared
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K] [LE K] [LT K] [LawfulOrderLT K]
  [IsLinearOrder K] [OrderedRing K]

/-- k² times the squared relative acceleration error at (x,y,z).
The exact normalized field is (x,y,z)/t³ for distance t. -/
def score (r a b c x y z t : K) : K :=
  (1+r*r)^2 + t^4*(a*a+b*b+c*c) - 2*(1+r*r)*t*(a*x+b*y+c*z)

theorem scoreIdentity (r a b c x y z t : K) (length : x*x+y*y+z*z = t*t) :
    let k := 1+r*r
    (k*x-t^3*a)^2 + (k*y-t^3*b)^2 + (k*z-t^3*c)^2 =
      t*t*score r a b c x y z t := by
  dsimp [score]
  grind

def Covers (r a b c s : K) : Prop :=
  ∀ x y z t : K, 0 < t → x*x+y*y+z*z = t*t →
    (x-1)^2+y*y+z*z ≤ r*r → score r a b c x y z t ≤ s

private theorem radial {x y z t : K} (ht : 0 < t) (len : x*x+y*y+z*z = t*t) :
    (t-1)^2 ≤ (x-1)^2+y*y+z*z := by
  have hy := sq_nonneg (a:=y)
  have hz := sq_nonneg (a:=z)
  have h := sq_nonneg (a:=t-x)
  have htx : x ≤ t := by
    apply Classical.byContradiction
    intro hlt
    have := mul_pos ht (show 0 < x-t by grind)
    grind
  grind

/-- The scaled central field works at every point of the ball. -/
theorem upper {r : K} (hr : 0 ≤ r) (small : r < 1) : Covers r 1 0 0 (4*r*r) := by
  intro x y z t ht len ball
  have r2 := sq_nonneg (a:=r)
  have t2 := sq_nonneg (a:=t)
  have bound := radial ht len
  have inner := mul_pos (show 0 < 1-r by grind) (show 0 < 1+r by grind)
  have factor := mul_nonneg (show 0 ≤ 1-r*r by grind) (show 0 ≤ t+1 by grind)
  have h₁ := mul_nonneg (show 0 ≤ r*r-(t-1)^2 by grind)
      (show 0 ≤ t*t+(1-r*r)*(t+1) by grind)
  have h₂ := mul_nonneg (mul_nonneg (show 0 ≤ 1+r*r by grind) (show 0 ≤ t by grind))
      (show 0 ≤ r*r-(1+t*t-2*x) by grind)
  unfold score
  grind

/-- The near and far points suffice for a converse for every vector.
The second term is a penalty for choosing any other vector. -/
theorem lower {r a b c s : K} (hr : 0 ≤ r) (small : r < 1) (h : Covers r a b c s) :
    4*r*r + (1-r*r)^2*((a-1)^2+b*b+c*c) ≤ s := by
  have near := h (1-r) 0 0 (1-r) (by grind) (by grind) (by grind)
  have far := h (1+r) 0 0 (1+r) (by grind) (by grind) (by grind)
  have h₁ := mul_le_mul_of_nonneg_left near (sq_nonneg (a:=1+r))
  have h₂ := mul_le_mul_of_nonneg_left far (sq_nonneg (a:=1-r))
  unfold score at h₁ h₂
  have rr := sq_nonneg (a:=r)
  apply Classical.byContradiction
  intro fail
  have := mul_pos (show 0 < 1+r*r by grind)
    (show 0 < 4*r*r + (1-r*r)^2*((a-1)^2+b*b+c*c) - s by grind)
  grind

theorem minimax {r s : K} (hr : 0 ≤ r) (small : r < 1) :
    (∃ a b c : K, Covers r a b c s) ↔ 4*r*r ≤ s := by
  constructor
  · rintro ⟨a,b,c,h⟩
    have h₁ := lower hr small h
    have ha := sq_nonneg (a:=a-1)
    have hb := sq_nonneg (a:=b)
    have hc := sq_nonneg (a:=c)
    have h₂ := mul_nonneg (sq_nonneg (a:=1-r*r)) (show 0 ≤ (a-1)^2+b*b+c*c by grind)
    grind
  · intro hs
    refine ⟨1, 0, 0, ?_⟩
    intro x y z t ht len ball
    exact le_trans (upper hr small x y z t ht len ball) hs

/-- No other direction or scale attains the optimum. -/
theorem unique {r a b c : K} (hr : 0 ≤ r) (small : r < 1)
    (h : Covers r a b c (4*r*r)) : a = 1 ∧ b = 0 ∧ c = 0 := by
  have bound := lower hr small h
  have hp := mul_pos (show 0 < 1-r by grind) (show 0 < 1+r by grind)
  have hp2 := mul_pos (show 0 < 1-r*r by grind) (show 0 < 1-r*r by grind)
  have ha := sq_nonneg (a:=a-1)
  have hb := sq_nonneg (a:=b)
  have hc := sq_nonneg (a:=c)
  have vanish : (a-1)^2+b*b+c*c = 0 := by
    apply Classical.byContradiction
    intro hn
    have := mul_pos hp2 (show 0 < (a-1)^2+b*b+c*c by grind)
    grind
  have ax : (a-1)*(a-1) = 0 := by grind
  have by' : b*b = 0 := by grind
  have cz : c*c = 0 := by grind
  grind

end PairMotion.Shared
