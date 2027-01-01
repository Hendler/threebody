import Four

/-!
Instantaneous Newtonian calculation for the unit triangle with masses 1,4,1.
Coordinates are doubled to keep all identities integral. The derivative
recurrences come from the ordinary product and chain rules (see the note).
-/

namespace PairMotion
open Lean.Grind

variable {K : Type} [CommRing K]

private def scale (c : K) (p : V3 K) : V3 K := ⟨c*p.x, c*p.y, c*p.z⟩

private def add (p q : V3 K) : V3 K := ⟨p.x+q.x, p.y+q.y, p.z+q.z⟩

/-- Four times the derivatives (orders 0 to 5) of one squared distance.
p,u and q,v are twice the position and velocity differences from i to
j and i to k. The three f values are the second derivatives of inverse
cubed lengths in cyclic order ij, jk, ki. -/
def edgeJet (p u q v : V3 K) (mi mj mk fij fjk fki : K) :=
  let a := -(mi+mj)*fij - mk*fjk
  let b := mk*(fjk-fki)
  let acc := scale (-6) p
  let jerk := scale (-6) u
  let fourth := add (scale (36+a) p) (scale b q)
  let fifth := add (scale (36+3*a) u) (scale (3*b) v)
  (dot p p,
   2*dot p u,
   2*dot p acc + 2*dot u u,
   2*dot p jerk + 6*dot u acc,
   2*dot p fourth + 8*dot u jerk + 6*dot acc acc,
   2*dot p fifth + 10*dot u fourth + 20*dot acc jerk)

/-- Initial positions are (0,0,0), (1,0,0), (1/2,r/2,0). Rotate with
rate s about the vertical and give the third vertex unit vertical speed. -/
def spinJets (r s : K) :=
  let ab : V3 K := ⟨2,0,0⟩
  let bc : V3 K := ⟨-1,r,0⟩
  let ca : V3 K := ⟨-1,-r,0⟩
  let u : V3 K := ⟨0,2*s,0⟩
  let v : V3 K := ⟨-s*r,-s,2⟩
  let w : V3 K := ⟨s*r,-s,-2⟩
  (edgeJet ab u (scale (-1) ca) (scale (-1) w) 1 4 1 15 12 12,
   edgeJet bc v (scale (-1) ab) (scale (-1) u) 4 1 1 12 12 15,
   edgeJet ca w (scale (-1) bc) (scale (-1) v) 1 1 4 12 15 12)

/-- Both signs give identical readings through order four. At order five
the differences in the unscaled readings are 0, −12r and 48r. -/
theorem spinSplit (r s : K) (hr : r*r = 3) (hs : s*s = 1) :
    spinJets r s =
      ((4,0,-40,0,264,0), (4,0,-32,0,180,-24*s*r), (4,0,-32,0,144,96*s*r)) := by
  simp only [spinJets, edgeJet, scale, add, dot, Prod.mk.injEq]
  grind

end PairMotion
