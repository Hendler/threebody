import Plane

/-!
Exact algebra for detecting one exterior source. The readings have
already had the known mutual gravity subtracted. The inverse-cube law,
time derivatives and noise estimates are separate.
-/
namespace PairMotion.Detector
open Std Lean.Grind PairMotion.Plane

variable {K : Type} [Field K]

def diff (a b : V3 K) : V3 K := ⟨a.x-b.x, a.y-b.y, a.z-b.z⟩
def scale (k : K) (a : V3 K) : V3 K := ⟨k*a.x, k*a.y, k*a.z⟩
def det (a b c : V3 K) := dot (cross a b) c

/-- s is the source, p and q two observers. The effective weights u and v
are the inverse-cube coefficients for gravity or their changes in time
derivative for a corrected jerk jump. -/
def residual (s p q : V3 K) (u v : K) :=
  diff (scale u (diff s p)) (scale v (diff s q))

def normal (p q d : V3 K) := cross (diff p q) d

/-- For an axial linear tide, spin² gains q and bob² loses 2q. -/
theorem frequency {spinSq bobSq base q : K} (three : (3 : K) ≠ 0)
    (spin : spinSq = base+q) (bob : bobSq = base-2*q) :
    (spinSq-bobSq)/3 = q := by
  have := Field.div_mul_cancel (x := spinSq-bobSq) three
  grind

/-- The observed normal is a scalar multiple of the normal to the
triangle formed by the two observers and the unknown point. -/
theorem edgeNormal (s p q : V3 K) (u v : K) :
    normal p q (residual s p q u v) =
      scale (v-u) (cross (diff s p) (diff s q)) := by
  simp only [normal, residual, scale, diff, cross, V3.mk.injEq]
  grind

/-- The source belongs to each observed plane. -/
theorem incidence (s p q : V3 K) (u v : K) :
    dot (normal p q (residual s p q u v)) (diff s p) = 0 := by
  rw [edgeNormal]
  generalize diff s p = a
  generalize diff s q = b
  simp only [dot, scale, cross]
  grind

private theorem detScale (a b c : V3 K) (u v w : K) :
    det (scale u a) (scale v b) (scale w c) = u*v*w*det a b c := by
  simp only [det, scale, dot, cross]
  grind

private theorem detCross (a b c : V3 K) :
    det (cross a b) (cross b c) (cross c a) = (det a b c)^2 := by
  simp only [det, dot, cross]
  grind

/-- Each edge can independently supply gravity or a corrected jerk jump.
The determinant vanishes at equal coefficients or zero signed volume. -/
theorem determinant (s p q r : V3 K) (u v v' w w' u' : K) :
    det (normal p q (residual s p q u v))
        (normal q r (residual s q r v' w))
        (normal r p (residual s r p w' u')) =
    (v-u)*(w-v')*(u'-w')*(det (diff s p) (diff s q) (diff s r))^2 := by
  rw [edgeNormal, edgeNormal, edgeNormal, detScale, detCross]

private theorem intersection {a b c x y : V3 K}
    (nonsingular : det a b c ≠ 0)
    (h : dot a (diff x y) = 0) (i : dot b (diff x y) = 0)
    (j : dot c (diff x y) = 0) : x = y := by
  let d := diff x y
  have id : scale (det a b c) d =
      combination (cross b c) (cross c a) (cross a b) d
        (dot a d) (dot b d) (dot c d) 0 := by
    simp only [scale, det, combination, dot, cross, V3.mk.injEq]
    grind
  change dot a d = 0 at h
  change dot b d = 0 at i
  change dot c d = 0 at j
  rw [h, i, j] at id
  cases x
  cases y
  simp only [d, scale, diff, combination, V3.mk.injEq] at id ⊢
  grind

private theorem commonPlane {s t p q : V3 K} {u v U V : K}
    (h : residual s p q u v = residual t p q U V) :
    dot (normal p q (residual s p q u v)) (diff s t) = 0 := by
  have left := incidence s p q u v
  have right := incidence t p q U V
  rw [← h] at right
  simp only [dot, diff] at left right ⊢
  grind

/-- An off-plane source with unequal effective weights on each edge is
the only point that can explain these readings, even allowing the trial
weights to be different at the same vertex for different edges. -/
theorem unique {s t p q r : V3 K} {u v v' w w' u' U V V' W W' U' : K}
    (volume : det (diff s p) (diff s q) (diff s r) ≠ 0)
    (uv : u ≠ v) (vw : v' ≠ w) (wu : w' ≠ u')
    (pq : residual s p q u v = residual t p q U V)
    (qr : residual s q r v' w = residual t q r V' W)
    (rp : residual s r p w' u' = residual t r p W' U') :
    s = t := by
  apply intersection _ (commonPlane pq) (commonPlane qr) (commonPlane rp)
  rw [determinant]
  grind

/-- Each coefficient can then be recovered by a scalar triple product. -/
theorem coefficient (s p q r : V3 K) (u v : K) :
    det (residual s p q u v) (diff s q) (diff s r) =
      u * det (diff s p) (diff s q) (diff s r) := by
  unfold residual
  generalize diff s p = a
  generalize diff s q = b
  generalize diff s r = c
  simp only [det, dot, cross, scale, diff]
  grind

/-- A common coefficient k cancels the source velocity in relative jerk.
This identity holds component by component, with u and v the derivatives
of the two coefficients and S, P, Q the three velocities. -/
theorem jerk (k s p q S P Q u v : K) :
    (u*(s-p)+k*(S-P)) - (v*(s-q)+k*(S-Q)) + k*(P-Q) =
      u*(s-p)-v*(s-q) := by grind

/-- At a tie the old reading is independent of the location for fixed k.
One nonzero component p−q determines k. -/
theorem tied {p q k l : K} (s t : K) (separated : p ≠ q)
    (same : k*(s-p)-k*(s-q) = l*(t-p)-l*(t-q)) : k = l := by
  have h : (k-l)*(p-q) = 0 := by grind
  grind

/-- Eliminate the coefficient at the reference observer. For an inverse
distance t, g is the cubed ratio of the two distances. -/
theorem radialRelation {t alpha k ref g : K}
    (ratio : ref = k*g) (measured : alpha*t = k-ref) :
    t*alpha = k*(1-g) := by grind

/-- For a tied pair, kick the observers by i*n and j*n. Suppose the
derivatives of the inverse-cube coefficients change by f*i and f*j.
The jump in jerk plus the velocity correction is exactly one component
of residual s p q (f*i) (f*j). In the Newtonian application f = 3kZ/r². -/
theorem kickJump (k s p q S P Q u v i j n f : K) :
    ((u+f*i)*(s-p)+k*(S-(P+i*n))) - ((v+f*j)*(s-q)+k*(S-(Q+j*n))) -
      ((u*(s-p)+k*(S-P)) - (v*(s-q)+k*(S-Q))) + k*(i-j)*n =
      (f*i)*(s-p)-(f*j)*(s-q) := by grind

end PairMotion.Detector
