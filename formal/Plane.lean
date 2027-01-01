import Four

/-!
Algebra of the moving triangle. The calculus and the argument at a straight
crossing are in docs/turning-plane.md. Coordinates are relative to the center
of mass. The same identities apply to a nonunit area normal.
-/

namespace PairMotion.Plane
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- One Cartesian component of directed side BC. The three f's are the
components of BC/|BC|³, CA/|CA|³ and AB/|AB|³, with G absorbed in the masses. -/
theorem sideLaw (a b c f g h : K) :
    let accB := c*f-a*h
    let accC := a*g-b*f
    accC-accB = a*(f+g+h)-(a+b+c)*f := by
  dsimp
  grind

/-- The center and two sides recover the first vertex. Apply cyclically,
both to position and to velocity. -/
theorem recover {a b c x y z o : K}
    (center : (a+b+c)*o = a*x+b*y+c*z) (total : a+b+c ≠ 0) :
    o + (c*(x-z)-b*(y-x))/(a+b+c) = x := by
  have := Field.div_mul_cancel (x := c*(x-z)-b*(y-x)) total
  have : (a+b+c)*(o + (c*(x-z)-b*(y-x))/(a+b+c) - x) = 0 := by grind
  grind

def cross (a b : V3 K) : V3 K :=
  ⟨a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x⟩

/-- With q·n = 0 and its derivative zero, each body's contribution
to the rotation numerator is a square. u can be any projection axis. -/
theorem normalSquare {q v n p : V3 K} (u : V3 K)
    (inPlane : dot q n = 0) (velocity : dot q p = -dot v n) :
    dot (cross q v) (cross n p) = dot v n * dot v n ∧
    dot u (cross (cross q v) n) = -dot u q * dot v n := by
  have h : dot (cross q v) (cross n p) =
      dot q n * dot v p - dot q p * dot v n := by
    simp only [dot, cross]
    grind
  have g : dot u (cross (cross q v) n) =
      dot u v * dot q n - dot u q * dot v n := by
    simp only [dot, cross]
    grind
  rw [inPlane, velocity] at h
  rw [inPlane] at g
  grind

/-- d = J × n and d' = J × p when J is constant. -/
theorem nodeNumerator (j n p : V3 K) :
    dot j (cross (cross j n) (cross j p)) = dot j j * dot j (cross n p) := by
  simp only [dot, cross]
  grind

section Bound
variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

private theorem projection {x w d t u : K} (width : -d ≤ 2*x ∧ 2*x ≤ d) :
    4*t*u*x*w ≤ t*t*d*d + u*u*w*w := by
  have h₁ := sq_nonneg (a:=2*t*x-u*w)
  have h₂ : 0 ≤ t*t*((d-2*x)*(d+2*x)) :=
    mul_nonneg (by have := sq_nonneg (a:=t); grind) (mul_nonneg (by grind) (by grind))
  grind

/-- x,y,z are coordinates along the line measured from the midpoint
of the projected range. a,b,c are the masses. w,v,u are the velocities
normal to the instantaneous plane. s is their weighted sum of squares,
and h is the signed weighted moment. -/
theorem diameterBound {a b c x y z w v u d h s : K}
    (m₁ : 0 < a) (m₂ : 0 < b) (m₃ : 0 < c)
    (p₁ : -d ≤ 2*x ∧ 2*x ≤ d) (p₂ : -d ≤ 2*y ∧ 2*y ≤ d)
    (p₃ : -d ≤ 2*z ∧ 2*z ≤ d)
    (moment : h = a*x*w + b*y*v + c*z*u)
    (squares : s = a*w*w + b*v*v + c*u*u)
    (positive : 0 < s) :
    4*h*h ≤ (a+b+c)*d*d*s := by
  have h₁ := mul_le_mul_of_nonneg_left (projection (w:=w) (t:=s) (u:=2*h) p₁) (le_of_lt m₁)
  have h₂ := mul_le_mul_of_nonneg_left (projection (w:=v) (t:=s) (u:=2*h) p₂) (le_of_lt m₂)
  have h₃ := mul_le_mul_of_nonneg_left (projection (w:=u) (t:=s) (u:=2*h) p₃) (le_of_lt m₃)
  have sm : 8*s*h*(a*x*w+b*y*v+c*z*u) ≤
      (a+b+c)*s*s*d*d + 4*h*h*(a*w*w+b*v*v+c*u*u) := by grind
  rw [←moment, ←squares] at sm
  apply Classical.byContradiction
  intro hn
  have := mul_pos positive (show 0 < 4*h*h-(a+b+c)*d*d*s by grind)
  grind

private theorem endpoint {a b c w v u s k : K} (ma : 0 < a)
    (mb : 0 < b) (mc : 0 < c) (balance : a*w + b*v + c*u = 0)
    (squares : s = a*w*w+b*v*v+c*u*u) (hs : 0 < s)
    (large : a*(b+c) ≤ k) :
    (a+b+c)*(a*w)*(a*w) ≤ k*s := by
  have diff : a*(b+c)*s - (a+b+c)*(a*w)*(a*w) = a*b*c*((v-u)^2) := by
    have h : a*w*(a*w) = (b*v+c*u)*(b*v+c*u) := by
      rw [show a*w = -(b*v+c*u) by grind]
      grind
    rw [squares]
    grind
  have h₁ := mul_nonneg (le_of_lt (mul_pos (mul_pos ma mb) mc)) (sq_nonneg (a:=v-u))
  have h₂ := mul_le_mul_of_nonneg_right large (le_of_lt hs)
  grind

/-- For sorted projections x ≤ y ≤ z the signed moment is a blend of
two endpoint moments. Take k = maxᵢ mᵢ(M−mᵢ). -/
theorem massBound {a b c x y z w v u d h s k : K}
    (ma : 0 < a) (mb : 0 < b) (mc : 0 < c)
    (lo : x ≤ y) (hi : y ≤ z) (width : z-x ≤ d)
    (balance : a*w+b*v+c*u = 0) (moment : h = a*x*w + b*y*v + c*z*u)
    (squares : s = a*w*w+b*v*v+c*u*u) (hs : 0 < s)
    (ka : a*(b+c) ≤ k) (kc : c*(a+b) ≤ k) :
    (a+b+c)*h*h ≤ k*d*d*s := by
  have left := endpoint ma mb mc balance squares hs ka
  have right := endpoint (w:=u) (v:=w) (u:=v) mc ma mb (by grind) (by grind) hs kc
  have a₀ : 0 ≤ y-x := by grind
  have b₀ : 0 ≤ z-y := by grind
  have d₀ : 0 ≤ z-x := by grind
  have l := mul_le_mul_of_nonneg_left left (mul_nonneg d₀ a₀)
  have r := mul_le_mul_of_nonneg_left right (mul_nonneg d₀ b₀)
  have p := mul_nonneg (show 0 ≤ a+b+c by grind)
    (mul_nonneg (mul_nonneg a₀ b₀) (sq_nonneg (a:=a*w+c*u)))
  have hk : 0 ≤ k := by
    have := mul_pos ma (show 0 < b+c by grind)
    grind
  have ext := mul_nonneg (mul_nonneg hk (le_of_lt hs))
    (mul_nonneg (show 0 ≤ d-(z-x) by grind) (show 0 ≤ d+(z-x) by grind))
  have h' : h = -(y-x)*(a*w)+(z-y)*(c*u) := by grind
  rw [h']
  grind

/-- The angular speed is positive and satisfies the claimed bound.
The rate equation follows from the azimuth derivative of the line. -/
theorem oneWay {h s j rate m d : K} (nonzero : 0 < h*h)
    (positive : 0 < s) (spin : 0 < j)
    (azimuth : rate*(h*h) = j*s)
    (bound : 4*h*h ≤ m*d*d*s) :
    0 < rate ∧ 4*j ≤ m*d*d*rate := by
  have pos := mul_pos spin positive
  have hr : 0 < rate := by
    apply Classical.byContradiction
    intro hn
    have := mul_nonneg (show 0 ≤ -rate by grind) (le_of_lt nonzero)
    grind
  have scaled := mul_le_mul_of_nonneg_left bound (le_of_lt hr)
  refine ⟨hr, ?_⟩
  apply Classical.byContradiction
  intro hn
  have := mul_pos positive (show 0 < 4*j-m*d*d*rate by grind)
  grind

/-- At a straight crossing qᵢ=xᵢ e, so wᵢ=λ xᵢ by differentiating
qᵢ·n=0. With I=∑ mᵢ xᵢ², the speed becomes j/I. -/
theorem crossing {h s j rate inertia k : K}
    (nonzero : 0 < s)
    (moment : h = k*inertia) (normalEnergy : s = k*k*inertia)
    (azimuth : rate*(h*h) = j*s) :
    rate*inertia = j := by
  have : (rate*inertia-j)*s = 0 := by
    rw [moment,normalEnergy] at azimuth
    rw [normalEnergy]
    grind
  grind

end Bound
end PairMotion.Plane
