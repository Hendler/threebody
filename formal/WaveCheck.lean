import Lean.Data.Json
import Std.Data.HashMap

/-!
Recheck the prepared states directly. Polynomials have integer coefficients.
The formulas for the differential operator and the integrals come from
docs/triangle-wave.md. No floating point or fitted error bars are inputs.
-/
namespace PairMotion.WaveCheck
open Lean

private structure Power where
  i : Nat
  j : Nat
  k : Nat
  deriving BEq, Hashable

private abbrev Poly := Std.HashMap Power Int

private def put (p : Poly) (t : Power) (c : Int) : Poly :=
  let v := p.getD t 0 + c
  if v == 0 then p.erase t else p.insert t v

private def scale (n : Int) (p : Poly) : Poly := p.map fun _ c => n*c

private def product (a b : Poly) : Poly :=
  a.fold (fun r t u =>
    b.fold (fun m s v => put m ⟨t.i+s.i,t.j+s.j,t.k+s.k⟩ (u*v)) r) {}

local instance : Add Poly := ⟨fun a b => b.fold put a⟩
local instance : Sub Poly := ⟨fun a b => b.fold (fun r t c => put r t (-c)) a⟩
local instance : Mul Poly := ⟨product⟩

private def x := put {} ⟨1,0,0⟩ 1
private def y := put {} ⟨0,1,0⟩ 1
private def z := put {} ⟨0,0,1⟩ 1
private def sides := #[y+z, z+x, x+y]
private def abc := (y+z)*(z+x)*(x+y)

private def readPoly (json : Json) (odd : Bool) : Except String Poly := do
  let mut p : Poly := {}
  let block ← json.getObjVal? (if odd then "odd" else "even")
  if (← (← block.getObjVal? "decay").getStr?) != (if odd then "2/3" else "8/5") ||
      (← (← block.getObjVal? "energy").getStr?) !=
        (if odd then "-283/625" else "-5359/5000") then throw "unexpected constants"
  for row in ← (← block.getObjVal? "terms").getArr? do
    let #[a,b,c,d] := ← row.getArr? | throw "expected three powers and a coefficient"
    let i ← a.getNat?
    let j ← b.getNat?
    let k ← c.getNat?
    let v ← d.getInt?
    if odd then
      if i >= j then throw "odd seed"
      p := put (put p ⟨i,j,k⟩ v) ⟨j,i,k⟩ (-v)
    else
      if i > j || j > k then throw "even seed"
      let terms : List Power :=
        [⟨i,j,k⟩,⟨i,k,j⟩,⟨j,i,k⟩,⟨j,k,i⟩,⟨k,i,j⟩,⟨k,j,i⟩]
      for t in terms.eraseDups do p := put p t v
  return p

-- Multiply the side derivative by 2d for a decay of n/d.
private def deriv (n d : Int) (side : Nat) (p : Poly) : Poly := Id.run do
  let mut q := scale (-n) p
  for (t,v) in p do
    if t.i > 0 then q := put q { t with i := t.i-1 } (v*t.i*(if side == 0 then -d else d))
    if t.j > 0 then q := put q { t with j := t.j-1 } (v*t.j*(if side == 1 then -d else d))
    if t.k > 0 then q := put q { t with k := t.k-1 } (v*t.k*(if side == 2 then -d else d))
  return q

-- Return the residual numerator and its common denominator. Energy is -u/v.
private def residual (n d u v : Int) (p : Poly) : Poly × Int := Id.run do
  let q := 2*d
  let diff := deriv n d
  let mut num := scale (2*u*q*q) (abc*p)
  for i in [:3] do
    let j := (i+1)%3
    let k := (i+2)%3
    let a := sides[i]!
    let b := sides[j]!
    let c := sides[k]!
    num := num - scale (2*v) (abc * diff i (diff i p))
    num := num - scale (2*v*q) (b*c * (scale 2 (diff i p) + scale q p))
    num := num - scale v (a*(b*b+c*c-a*a) * diff j (diff k p))
  return (num, 2*v*q*q)

private def fact (n : Nat) : Nat :=
  (List.range n).foldl (fun a k => a*(k+1)) 1

private def simplex (i j k : Nat) : Rat :=
  (fact i * fact j * fact k : Rat) / (fact (i+j+k+2) : Rat)

/-- Fraction of a monomial with y>x from the binomial tail at 1/2. -/
private def half (i j : Nat) : Rat := Id.run do
  let n := i+j+1
  let mut total := 0
  for l in [i+1:n+1] do
    total := total + fact n / (fact l * fact (n-l))
  return (total : Rat) / (2^n : Nat)

private def integral (p : Poly) (rate : Rat) (event := false) : Rat :=
  p.fold (fun (r : Rat) (t : Power) (v : Int) =>
    let n := t.i+t.j+t.k
    let frac := if event then half t.i t.j else 1
    r + v * frac * simplex t.i t.j t.k * fact (n+2) / rate^(n+3)) 0

-- zeta(2) lies between this rational and this rational + 2/2^96.
private def zeta : Rat := Id.run do
  let mut h : Rat := 0
  let mut a : Rat := 0
  for n in [1:97] do
    h := h + 1 / (n : Rat)
    a := a + 2*h / (n*2^n : Nat)
  return a

private def twoPoles (i j k : Nat) : Rat := Id.run do
  -- Rational part after removing (-1)^k * zeta(2).
  let mut r : Rat := 0
  for m in [1:k+1] do
    r := (2 : Rat)/(m*m : Nat) - r
  for b in [:j] do
    r := r - (fact b * fact k : Rat) / ((b+k+1)*fact (b+k+1) : Nat)
  for a in [:i] do
    r := r - (fact a * fact j * fact k : Rat) / ((a+k+1)*fact (a+j+k+1) : Nat)
  return r

private def inverse (p : Poly) (rate : Rat) : Option Rat := do
  let mut r : Rat := 0
  let mut w : Rat := 0
  for (t,v) in p do
    let i := t.i
    let j := t.j
    let k := t.k
    let n := i+j+k
    guard (n > 0)
    let scale := (v : Rat)*fact (n-1)/(2*rate^n)
    r := r + scale * (twoPoles i j k + twoPoles j k i + twoPoles k i j)
    w := w + scale * ((-1 : Rat)^i + (-1 : Rat)^j + (-1 : Rat)^k)
  return r + w*(if w < 0 then zeta else zeta + (2 : Rat)/(2^96 : Nat))

private def check (doc : String) : Except String Bool := do
  let data ← Json.parse doc
  let p ← readPoly data false
  let q ← readPoly data true
  let a := integral (abc*p*p) (16/5)
  let b := integral (abc*q*q) (4/3)
  let c := integral (abc*p*q) (8/5+2/3) true
  if a <= 0 || b <= 0 || c <= 0 then return false
  let scaled := (100000*c)^2
  if !(13639^2 * a*b < scaled && scaled < 13640^2 * a*b) then return false
  let (u,d) := residual 8 5 5359 5000 p
  let (v,e) := residual 2 3 283 625 q
  let some ru := inverse (u*u) (16/5) | return false
  let some rv := inverse (v*v) (4/3) | return false
  return ru > 0 && rv > 0 && ru/(a*d^2) + rv/(b*e^2) < 2*(46/100000)^2

example : (twoPoles 0 4 0 == twoPoles 4 0 0) = true := by decide +kernel
#guard inverse abc 2 == some (1/8)
#guard half 1 0 == 1/4 && integral abc 2 == 7/32
#guard (check (include_str "../examples/triangle-wave.json")).toOption == some true


end PairMotion.WaveCheck
