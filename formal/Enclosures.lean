import Lean.Data.Json

/-!
Independent exact arithmetic check of the hypotheses used for the
first-day bound. Parse the archived decimal inputs directly as rationals.
The calculus is in docs/omission.md and the elimination in Omission.lean.
-/
namespace PairMotion.Enclosures
open Lean

private def duration : Rat := 86400
private def h := duration * duration
private def maxL : Rat := 7 / 100000000000
private def maxB : Rat := 5 / 10000000000
private def maxE : Rat := 16 / 10000000000000000000

private def masses : Array Rat :=
  #[398601, 4903, 132712440042, 22032, 324859, 42829, 126712765, 37940586, 5794557, 6836528]

private def radius (i : Nat) : Rat :=
  if i == 0 then 30000 else if i == 1 then 50000 else 500000

private def rational (x : Json) : Except String Rat := do
  let n ← x.getNum?
  return (n.mantissa : Rat) / ((10 : Rat) ^ n.exponent)

private def separation (a b : Array Rat) : Rat := Id.run do
  let mut xx : Rat := 0
  let mut xv : Rat := 0
  let mut vv : Rat := 0
  for k in [:3] do
    let x := a[k]! - b[k]!
    let v := a[k+3]! - b[k+3]!
    xx := xx + x*x
    xv := xv + x*v
    vv := vv + v*v
  let t := if vv == 0 then 0 else max 0 (min duration (-xv / vv))
  let sq := xx + 2*t*xv + t*t*vv
  let r : Rat := Nat.sqrt sq.floor.toNat
  return if r*r ≤ sq then r else 0

private def enclosure (input : Json) : Except String Bool := do
  let states ← (← input.getArr?).mapM fun row => do
    (← row.getArr?).mapM rational
  if states.size != 10 || !states.all (fun row => row.size == 6) then return false
  for i in [:10] do
    let mut force : Rat := 0
    let mut L : Rat := 0
    let mut B : Rat := 0
    let mut E : Rat := 0
    for j in [:10] do
      if i == j then continue
      let d := separation states[i]! states[j]! - radius i - radius j
      if d ≤ 0 then return false
      let a := masses[j]! / (d*d)
      force := force + a
      if i ≥ 3 && j ≥ 3 then B := B + a
      else L := L + 4*a/d
      if i < 3 && j ≥ 3 then E := E + 2*a/d
    if force*h ≥ 2*radius i || L > maxL || B > maxB || E > maxE then return false
  return true

private def checkAll (source : String) : Except String Bool := do
  let data ← Json.parse source
  let names ← data.getObjVal? "bodies"
  let expected := #["Earth", "Moon", "Sun", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
  if names != toJson expected then return false
  for name in ["de440", "inpop21a"] do
    let starts ← data.getObjVal? name
    for month in [1:13] do
      let key := (if month < 10 then "2024-0" else "2024-") ++ toString month
      if !(← enclosure (← starts.getObjVal? key)) then return false
  -- Multiply the km result by 10^9 to express it in micrometres.
  return maxL*h < 12 && 1000000000*30*maxE*maxB*h*h < 4*(12-maxL*h)*(30-maxL*h)

#guard (checkAll (include_str "../examples/lunar-states.json")).toOption == some true

end PairMotion.Enclosures
