import Range

/-!
An executable check of the data, separate from the kernel proof in Range.
Recompute from archived flight times and predicted ranges in integer units
of 1/(2 × 10^13) m. No Python computations are imported at check time.
-/

namespace PairMotion.Range

private def scale : Nat := 20000000000000

private def miss (observed : Nat) (value : String) : Option Nat := do
  let [metres, mm] := value.splitOn "." | none
  guard (mm.length == 3)
  let predicted := ((← metres.toNat?) * 1000 + (← mm.toNat?)) * (scale / 1000)
  return (predicted - observed) + (observed - predicted)

private def parse (line : String) : Option (Nat × Nat × Nat) := do
  let [_, _, ticks, _, _, _, monthly, jpl, _, annual] := line.splitOn "," | none
  let observed := (← ticks.toNat?) * 299792458
  return (← miss observed jpl, ← miss observed monthly, ← miss observed annual)

private def verifyData (source : String) : Bool := Id.run do
  let lines := (source.trimAscii.toString.splitOn "\n").drop 1
  let some rows := lines.mapM parse | return false
  if rows.length != 963 then return false
  let monthly := rows.map fun r => (r.1, r.2.1)
  let annual := rows.map fun r => (r.1, r.2.2)
  let score := fun (m : Nat) => (count (m * scale) monthly, count (m * scale) annual)
  return score 0 == (952, 960) && score 10 == (539, 824) &&
    score 35 == (482, 714) && score 36 == (481, 708) &&
    score 111 == (103, 482) && score 112 == (86, 480)

#guard verifyData (include_str "../examples/grasse-2024.csv")

-- Compare the two forecasts with the source they start from. The table
-- uses six decimal places in metres. No observed range enters the check.
private def micrometres (s : String) : Option Nat := do
  let [m, u] := s.splitOn "." | none
  guard (u.length == 6)
  return (← m.toNat?) * 1000000 + (← u.toNat?)

private def difference (a b : String) : Option Nat := do
  let x ← micrometres a
  let y ← micrometres b
  return (x - y) + (y - x)

private def checkSwaps (source : String) : Bool := Id.run do
  let lines := (source.trimAscii.toString.splitOn "\n").drop 1
  let mut grasse := 0
  let mut apache := 0
  let mut largest := 0
  for line in lines do
    let [station, _, _, jpl, jm, _, inpop, im, _] := line.splitOn "," | return false
    if station == "Grasse" then grasse := grasse + 1
    else if station == "Apache Point" then apache := apache + 1
    else return false
    let some j ← pure (difference jpl jm) | return false
    let some i ← pure (difference inpop im) | return false
    largest := max largest (max j i)
  return grasse == 963 && apache == 131 && 26000 < largest && largest < 27000

#guard checkSwaps (include_str "../examples/lunar-ranges.csv")

end PairMotion.Range
