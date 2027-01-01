import Four

/-!
Local mechanics of a radial velocity impulse. The hypotheses are the
one-sided polar product rules projected on an instantaneous tangent.
No time integration or differentiability is assumed by the algebra below.
-/

namespace PairMotion
open Lean.Grind

variable {K : Type} [Field K]

/-- r = ρ e, with unit ray e. Its speed changes by k ρ along the ray.
Here z is the jump in e'', t is the continuous e', b is the jump in ρ''
and c is the jump in the radial component of r''. -/
def RadialJump (ρ k b c : K) (e t z : V3 K) : Prop :=
  ρ*z.x + 2*(k*ρ)*t.x + b*e.x = c*e.x ∧
  ρ*z.y + 2*(k*ρ)*t.y + b*e.y = c*e.y ∧
  ρ*z.z + 2*(k*ρ)*t.z + b*e.z = c*e.z

/-- n is the tangent pointing from the kicked ray toward the other ray.
If only the first ray has an acceleration jump, the jump in their angle's
second derivative is −n·z. This reads the signed rate n·t. -/
theorem pulseLaw {ρ k b c : K} {e t z n : V3 K}
    (pos : ρ ≠ 0) (tangent : dot n e = 0) (jump : RadialJump ρ k b c e t z) :
    -(dot n z) = 2*k*dot n t := by
  have h : ρ * (dot n z + 2*k*dot n t) = (c-b) * dot n e := by
    unfold RadialJump at jump
    unfold dot
    grind
  rw [tangent] at h
  grind

/-- For two kicked rays the sum comes from the angular rate and the
weighted sum from the jump. Distinct kick rates separate the projections. -/
theorem twoRates {a b i j rate jump : K} (two : (2 : K) ≠ 0)
    (ne : a ≠ b) (hr : rate = -(i+j))
    (hj : jump = 2*a*i + 2*b*j) :
    (2*(a-b))*i = jump + 2*b*rate ∧
    ∀ u v, rate = -(u+v) → jump = 2*a*u + 2*b*v → i = u ∧ j = v := by
  constructor
  · grind
  · intro u v h₁ h₂
    have hv : 2*(a-b)*(i-u) = 0 := by grind
    grind

/-- Use squared distances directly. The diagonal curvature jumps remove
unknown radial acceleration changes c and d. The off-diagonal jump then
separates both pre-kick position-velocity products i and j. -/
theorem mixedJump {a b c d x y z dx dy dz xx yy zz i j : K}
    (two : (2 : K) ≠ 0) (ne : a ≠ b) (hx : x ≠ 0) (hy : y ≠ 0)
    (h₁ : xx = 2*c*x+2*a*dx+2*a*a*x)
    (h₂ : yy = 2*d*y+2*b*dy+2*b*b*y)
    (h₃ : zz = (c+d+2*a*b)*z+2*b*i+2*a*j) (hr : dz = i+j) :
    let u := (xx-2*a*dx)/(2*x)-a*a
    let v := (yy-2*b*dy)/(2*y)-b*b
    u = c ∧ v = d ∧
    (2*a*dz-(zz-(u+v+2*a*b)*z))/(2*(a-b)) = i := by
  intro u v
  have hu := Field.div_mul_cancel (x := xx-2*a*dx) (show 2*x ≠ 0 by grind)
  have hv := Field.div_mul_cancel (x := yy-2*b*dy) (show 2*y ≠ 0 by grind)
  have h₄ : u = c := by
    have : 2*x*(u-c) = 0 := by unfold u; grind
    grind
  have h₅ : v = d := by
    have : 2*y*(v-d) = 0 := by unfold v; grind
    grind
  refine ⟨h₄, h₅, ?_⟩
  rw [h₄,h₅]
  clear h₄ h₅ hu hv h₁ h₂ u v hx hy x y xx yy dx dy
  have := Field.div_mul_cancel (x := 2*a*dz-(zz-(c+d+2*a*b)*z))
    (show 2*(a-b) ≠ 0 by grind)
  have hf : 2*(a-b)*((2*a*dz-(zz-(c+d+2*a*b)*z))/(2*(a-b))-i) = 0 := by grind
  grind

end PairMotion
