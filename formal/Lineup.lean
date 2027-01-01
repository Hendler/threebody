import Std

/-!
The first lineup. These arguments use signed area, torques and the
mean value property. See docs/side-order.md for their analytic inputs.
-/

namespace PairMotion.Lineup
open Std Lean.Grind Lean.Grind.OrderedRing
variable {R : Type} [Field R]

/-- u=(x,y), v=(z,w) and their rates are (p,q), (r,s).
The quotient rule for (u·v)/det(u,v), before division by area squared. -/
theorem medianRate (x y z w p q r s : R) :
    (p*z+q*w+x*r+y*s)*(x*w-y*z)-(x*z+y*w)*(p*w-q*z+x*s-y*r) =
    (z^2+w^2)*(x*q-y*p)-(x^2+y^2)*(z*s-w*r) := by grind

/-- Median torque with either choice of reference force coefficient.
A,B,C are masses and a,b,c are the three values of φ. -/
def torque (A B C a b c : R) := (2*A+C)*(b-a)+2*(B-A)*(c-a)

theorem fromForces (A B C a b c : R) :
    2*(A*b-B*a)-(2*(A-B)*c+C*(a-b)) = torque A B C a b c ∧
    torque A B C a b c = (2*B+C)*(b-a)+2*(A-B)*(b-c) := by
  unfold torque
  grind

/-- Twice the coefficient along the base times the squared base length
is the second derivative of the squared side gap at a resting tie. -/
theorem tie (A B C d c r : R) :
    r^2 * torque A B C d d c = 2*((A-B)*r^2*(d-c)) := by
  unfold torque
  grind

/-- With area zero, equality of the pair distances forces either the
base or its median to vanish. -/
theorem endpoint {x y z w : R} (flat : x*w-y*z = 0)
    (base : x^2+y^2 ≠ 0) (median : z^2+w^2 ≠ 0) : x*z+y*w ≠ 0 := by
  have h : (x^2+y^2)*(z^2+w^2) = (x*z+y*w)^2+(x*w-y*z)^2 := by grind
  grind

/-- The two event functions used by the interval checker. u = w²
with w = a + ib and y = x + ih, d = |y|-x. -/
theorem factors {a b x h d : R} (root : h^2 = d^2+2*d*x) :
    let f := a*h+b*d
    let g := a*d-b*h
    f*g = d*((a^2-b^2)*h-2*a*b*x) ∧
    f^2-g^2 = 2*d*((a^2-b^2)*x+2*a*b*h) := by
  dsimp
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

/-- Each of the two comparisons works when applied to an extreme
whose opposite mass is no greater than the rival's. -/
theorem sign {A B C a b c : R} (ha : 0 < A) (hb : 0 < B) (hc : 0 < C)
    (gap : a < b)
    (extreme : (A ≤ B ∧ a ≤ c) ∨ (B ≤ A ∧ c ≤ b)) :
    0 < torque A B C a b c := by
  rcases extreme with h | h
  · have := mul_pos (show 0 < 2*A+C by grind) (show 0 < b-a by grind)
    have := mul_nonneg (show 0 ≤ 2*(B-A) by grind) (show 0 ≤ c-a by grind)
    unfold torque
    grind
  · have := mul_pos (show 0 < 2*B+C by grind) (show 0 < b-a by grind)
    have := mul_nonneg (show 0 ≤ 2*(A-B) by grind) (show 0 ≤ b-c by grind)
    rw [(fromForces A B C a b c).2]
    grind

/-- The middle mass test keeps the side and median torques of both
comparisons oppositely signed. The force coefficients reverse the ranks. -/
theorem both {A B C a b c : R} (ha : 0 < A) (hb : 0 < B) (hc : 0 < C)
    (ab : a < b) (bc : b < c) (ma : A ≤ B) (mc : C ≤ B) :
    0 < C*(b-a) ∧ 0 < torque A B C a b c ∧
    0 < A*(c-b) ∧ 0 < torque B C A b c a :=
  ⟨mul_pos hc (by grind), sign ha hb hc ab (.inl ⟨ma,by grind⟩),
   mul_pos ha (by grind), sign hb hc ha bc (.inr ⟨mc,by grind⟩)⟩

/-- Standard mean value conclusion on intervals [0,t]. -/
def MeanValue (f df : R → R) (T : R) :=
  ∀ t, 0 < t → t ≤ T → ∃ s, 0 < s ∧ s < t ∧ f t - f 0 = t * df s

/-- The positive derivative signs only need to hold in the open
interval, even if T is the proposed first tie. -/
theorem noTie {T : R} {K H Q dK dH dQ : R → R}
    (time : 0 < T) (restK : K 0 = 0) (restH : H 0 = 0) (start : 0 ≤ Q 0)
    (mk : MeanValue K dK T) (mh : MeanValue H dH T) (mq : MeanValue Q dQ T)
    (forces : ∀ s, 0 < s → s < T → 0 < dK s ∧ dH s < 0)
    (rate : ∀ s, 0 < s → s < T → 0 < K s → H s < 0 → 0 < dQ s) :
    Q 0 < Q T ∧ 0 < Q T := by
  obtain ⟨s,hs,st,hq⟩ := mq T time (by grind)
  obtain ⟨u,hu,us,hk⟩ := mk s hs (by grind)
  obtain ⟨v,hv,vs,hh⟩ := mh s hs (by grind)
  have ku := mul_pos hs (forces u hu (by grind)).1
  have hv' := mul_pos hs (show 0 < -dH v by have := (forces v hv (by grind)).2; grind)
  have := mul_pos time (rate s hs st (by grind) (by grind))
  grind

theorem growing {D k h x y q : R} (hk : 0 < k) (hh : h < 0)
    (hx : 0 < x) (hy : 0 < y) (rate : D^2*q = y*k-x*h) : 0 < q := by
  have := mul_pos hy hk
  have := mul_pos hx (show 0 < -h by grind)
  by_cases H : 0 < q
  · exact H
  have := mul_nonneg (sq_nonneg (a:=D)) (show 0 ≤ -q by grind)
  grind

/-- The collinear triangle relation makes a tied maximum a collision. -/
theorem binary {a b c : R} (flat : a=b+c ∨ b=a+c ∨ c=a+b)
    (positive : 0 < a+b+c) (sides : 0 ≤ a ∧ 0 ≤ b ∧ 0 ≤ c)
    (tie : a=b ∧ c ≤ a ∨ a=c ∧ b ≤ a) :
    (a=0 ∧ 0<b ∧ 0<c) ∨ (b=0 ∧ 0<a ∧ 0<c) ∨ (c=0 ∧ 0<a ∧ 0<b) := by grind

/-- An intermediate value of zero for the endpoint difference a-b
forces AB=0 when c remains strictly shortest. -/
theorem bracket {X : Type} {a b c : X → R} {l r : X}
    (left : a l < b l) (right : b r < a r)
    (inside : X → Prop)
    (iv : a l - b l < 0 → 0 < a r - b r →
      ∃ x, inside x ∧ a x - b x = 0)
    (rank : ∀ x, inside x → 0 ≤ c x ∧ c x < a x ∧ c x < b x)
    (flat : ∀ x, inside x →
      a x = b x+c x ∨ b x = a x+c x ∨ c x = a x+b x) :
    ∃ x, inside x ∧ c x = 0 ∧ 0 < a x ∧ a x = b x := by
  obtain ⟨x,hx,gap⟩ := iv (by grind) (by grind)
  have rc := rank x hx
  have col := flat x hx
  exact ⟨x,hx,by grind,by grind,by grind⟩

end PairMotion.Lineup
