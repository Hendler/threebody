import Four

/-!
Cost of cancelling the leading difference between opposite spins. This is a
pointwise algebraic optimization. The Taylor coefficients and the reduction
from a dynamical model to this optimization are external inputs.
-/

namespace PairMotion
open Std Lean.Grind

/-- Acceleration coefficients at A, B, C, respectively. -/
structure MaskControl (K : Type) where
  a : V3 K
  b : V3 K
  c : V3 K

variable {K : Type} [Field K]

/-- Twice the projection on the unit edge from A to C when r = √3. -/
private def alongAC (r : K) (w : V3 K) := w.x + r*w.y

/-- The three values 2(xⱼ − xᵢ)·(wⱼ − wᵢ) in AB, BC, CA order.
The planar vertices are (0,0), (1,0) and (1/2,r/2). -/
def D (r : K) (w : MaskControl K) : K × K × K :=
  (2*(w.b.x - w.a.x),
   -(w.c.x - w.b.x) + r*(w.c.y - w.b.y),
   alongAC r w.c - alongAC r w.a)

/-- The prescribed gap in second derivatives, with the common t³ removed. -/
def masksGap (r : K) (u v : MaskControl K) : Prop :=
  ((D r v).1 - (D r u).1, (D r v).2.1 - (D r u).2.1, (D r v).2.2 - (D r u).2.2) =
    (0, -2*r, 8*r)

variable [LE K]

/-- Squared norm tests for a nonnegative per-body budget. -/
def withinMask (B : K) (w : MaskControl K) : Prop :=
  dot w.a w.a ≤ B*B ∧ dot w.b w.b ≤ B*B ∧ dot w.c w.c ≤ B*B

variable [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

private theorem squareBound {x y : K} (hy : 0 ≤ y) (h : x^2 ≤ y^2) :
    -y ≤ x ∧ x ≤ y := by
  constructor
  · apply Classical.byContradiction
    intro hn
    have := OrderedRing.mul_pos (show 0 < -x - y by grind) (show 0 < -x + y by grind)
    grind
  · apply Classical.byContradiction
    intro hn
    have := OrderedRing.mul_pos (show 0 < x - y by grind) (show 0 < x + y by grind)
    grind

-- The squared perpendicular component gives a sharp projection bound.
private theorem projectionBound {r B : K} (h : r*r = 3) (hb : 0 ≤ B) (w : V3 K)
    (hw : dot w w ≤ B*B) : -(2*B) ≤ alongAC r w ∧ alongAC r w ≤ 2*B := by
  have identity : (alongAC r w)^2 + (r*w.x - w.y)^2 + 4*w.z^2 = 4*dot w w := by
    unfold alongAC dot
    grind
  have hp := OrderedRing.sq_nonneg (a := r*w.x - w.y)
  have hz := OrderedRing.sq_nonneg (a := w.z)
  apply squareBound (by grind)
  grind

private theorem necessary {r B : K} (h : r*r = 3) (hb : 0 ≤ B)
    {u v : MaskControl K} (hu : withinMask B u) (hv : withinMask B v)
    (gap : masksGap r u v) : r ≤ B := by
  have ua := projectionBound h hb u.a hu.1
  have uc := projectionBound h hb u.c hu.2.2
  have va := projectionBound h hb v.a hv.1
  have vc := projectionBound h hb v.c hv.2.2
  simp only [masksGap, D, Prod.mk.injEq] at gap
  grind

/-- The leading coefficient can be masked exactly if and only if the
per-body norm budget in each of the two worlds is at least √3. -/
theorem maskCost {r B : K} (hr : 0 < r) (h : r*r = 3) (hb : 0 ≤ B) :
    (∃ u v : MaskControl K, withinMask B u ∧ withinMask B v ∧ masksGap r u v) ↔
      r ≤ B := by
  constructor
  · rintro ⟨u, v, hu, hv, gap⟩
    exact necessary h hb hu hv gap
  · intro hB
    have hsq : 3 ≤ B*B := by
      have h₁ := OrderedRing.mul_le_mul_of_nonneg_left hB (Preorder.le_of_lt hr)
      have h₂ := OrderedRing.mul_le_mul_of_nonneg_right hB hb
      grind
    let v : MaskControl K :=
      ⟨⟨-r/2, -3/2, 0⟩, ⟨-r/2, 3/2, 0⟩, ⟨r/2, 3/2, 0⟩⟩
    let u : MaskControl K :=
      ⟨⟨r/2, 3/2, 0⟩, ⟨r/2, -3/2, 0⟩, ⟨-r/2, -3/2, 0⟩⟩
    refine ⟨u, v, ?_, ?_, ?_⟩
    · simp only [withinMask, u, dot]
      grind
    · simp only [withinMask, v, dot]
      grind
    · simp only [masksGap, D, alongAC, u, v, Prod.mk.injEq]
      grind

end PairMotion
