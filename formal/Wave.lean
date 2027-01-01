import Std

/-!
Algebraic steps for "Three bodies, two arrows". WaveCheck.lean checks the
two prepared states separately. The domain of the Schrödinger operator,
changes of variables, calculus and unitary evolution are in the written proof.
-/

namespace PairMotion.Wave
open Std Lean.Grind Lean.Grind.OrderedRing

variable {K : Type} [Field K]

/-- One Cartesian component. x,y,z are velocities relative to the center
moving at speed u. Multiply twice the internal kinetic energy by a*b*c
to avoid division by masses. Sum the identity over the three components. -/
theorem kineticSplit {a b c x y z p q : K} (u : K)
    (ha : a*x = p) (hb : b*y = q) (rest : a*x+b*y+c*z = 0) :
    a*b*c*(a*(x+u)^2+b*(y+u)^2+c*(z+u)^2-(a+b+c)*u^2) =
      b*c*p^2+a*c*q^2+a*b*(p+q)^2 := by
  grind

/-- Side lengths are a=y+z, b=z+x, c=x+y. Recover x from them.
The second identity gives b*c*cos(A) without trigonometry. -/
theorem sideIdentities (x y z : K) :
    let a := y+z
    let b := z+x
    let c := x+y
    b+c-a = 2*x ∧ b^2+c^2-a^2 = 2*(b*c-2*y*z) := by
  dsimp
  grind

/-- Twice the density of the trial wave after removing a common phase.
u,v are real modes, s,c are sine and cosine, h is the chosen sign. -/
theorem interference {s c h : K} (u v : K) (circle : s^2+c^2 = 1) (sign : h^2 = 1) :
    (u+h*s*v)^2+(h*c*v)^2 = u^2+v^2+2*h*s*u*v := by
  grind

section Bounds
variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

/-- Component norms on an event and its complement are (a,b) and (c,d).
The reverse triangle inequality bounds the RHS by squared wave distance. -/
theorem eventError {a b c d : K} (f : a^2+b^2 = 1) (g : c^2+d^2 = 1) :
    (a^2-c^2)^2 ≤ (a-c)^2+(b-d)^2 := by
  have h := sq_nonneg (a:=(a-c)^2+(b-d)^2)
  have k := sq_nonneg (a:=(a-c)*(b+d)+(b-d)*(a+c))
  have identity : 4*((a-c)^2+(b-d)^2-(a^2-c^2)^2) =
      ((a-c)^2+(b-d)^2)^2 + ((a-c)*(b+d)+(b-d)*(a+c))^2 := by grind
  grind

/-- 100000 times the error of the rounded sine formula. The analytic
norm bound supplies the error of the unrounded two-mode approximation. -/
def gap (p f : K) : K := 100000*p-(50000+13640*f)

theorem roundBound {p q f amp t : K}
    (small : 13639 ≤ 100000*amp) (large : 100000*amp ≤ 13640)
    (lo : -1 ≤ f) (hi : f ≤ 1) (model : 2*q = 1+2*amp*f)
    (below : -(46*t) ≤ 100000*(p-q)) (above : 100000*(p-q) ≤ 46*t) :
    -(1+46*t) ≤ gap p f ∧ gap p f ≤ 1+46*t := by
  have hu := mul_nonneg (show 0 ≤ 13640-100000*amp by grind) (show 0 ≤ 1+f by grind)
  have hl := mul_nonneg (show 0 ≤ 13640-100000*amp by grind) (show 0 ≤ 1-f by grind)
  unfold gap
  grind

/-- Less than half a percentage point through time 51/5. -/
theorem oneCycle {p f t : K} (time : 5*t ≤ 51)
    (err : -(1+46*t) ≤ gap p f ∧ gap p f ≤ 1+46*t) :
    -500 < gap p f ∧ gap p f < 500 := by
  grind

/-- At the first trial peak the probabilities differ by over 27 percentage
points. The time condition is t ≤ 2.54. -/
theorem firstPeak {p m t : K} (time : 50*t ≤ 127)
    (plus : -(1+46*t) ≤ gap p 1) (minus : gap m (-1) ≤ 1+46*t) :
    635 < 1000*p ∧ 1000*m < 365 ∧ 27 < 100*(p-m) := by
  unfold gap at *
  grind

end Bounds
end PairMotion.Wave
