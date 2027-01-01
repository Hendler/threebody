import Four
import Separation

/-!
Pass from the four-vector theorem to any label set. Finite lists of labels
represent formal sums with repetitions. Applying the four-vector theorem to
two such sums gives a pointwise tie. Biadditivity forces a single pair of
realizations to agree everywhere.
-/

namespace PairMotion
open Std Lean.Grind

variable {I K : Type} [Field K]

/-- The unobserved matrix of position-velocity dot products. -/
def mixedGram (P V : I → V3 K) (i j : I) : K := dot (P i) (V j)

/-- The position and velocity Gram matrices and the symmetric mixed entries
agree on every pair of labels. -/
def sameReadings (P V Q W : I → V3 K) : Prop :=
  ∀ i j, dot (P i) (P j) = dot (Q i) (Q j) ∧ dot (V i) (V j) = dot (W i) (W j) ∧
    dot (P i) (V j) + dot (P j) (V i) = dot (Q i) (W j) + dot (Q j) (W i)

local instance : Add (List I) := ⟨List.append⟩

private def plus (x y : V3 K) : V3 K := ⟨x.x+y.x, x.y+y.y, x.z+y.z⟩

private def total (P : I → V3 K) : List I → V3 K
  | [] => ⟨0, 0, 0⟩
  | i :: xs => plus (P i) (total P xs)

private theorem single (P : I → V3 K) (i : I) : total P [i] = P i := by
  simp only [total, plus, Semiring.add_zero]

private theorem append (P : I → V3 K) (xs ys : List I) :
    total P (xs + ys) = plus (total P xs) (total P ys) := by
  change total P (xs ++ ys) = _
  induction xs with
  | nil => simp only [List.nil_append, total, plus, AddCommMonoid.zero_add]
  | cons i xs ih =>
    simp only [List.cons_append, total, ih, plus, Semiring.add_assoc]

private theorem mixedAdd (P V : I → V3 K) : Biadd (mixedGram (total P) (total V)) := by
  constructor <;> intro x y z <;> simp only [mixedGram, append, plus, dot] <;> grind

private def sym (f : List I → List I → K) (x y : List I) := f x y + f y x

private theorem symAdd {f : List I → List I → K} (h : Biadd f) : Biadd (sym f) := by
  constructor <;> intro x y z <;> simp only [sym, h.1, h.2] <;> grind

-- An additive map out of lists is determined by singleton values.
private theorem additiveExt {f g : List I → K}
    (hf : ∀ x y, f (x + y) = f x + f y) (hg : ∀ x y, g (x + y) = g x + g y)
    (h : ∀ i, f [i] = g [i]) : f = g := by
  funext xs
  induction xs with
  | nil =>
    have a : f [] = f [] + f [] := hf [] []
    have b : g [] = g [] + g [] := hg [] []
    grind
  | cons i xs ih =>
    change f ([i] + xs) = g ([i] + xs)
    rw [hf, hg, h, ih]

private theorem biaddExt {f g : List I → List I → K} (hf : Biadd f) (hg : Biadd g)
    (h : ∀ i j, f [i] [j] = g [i] [j]) : f = g := by
  funext xs ys
  have rear (z : List I) (i : I) : f [i] z = g [i] z :=
    congrFun (additiveExt (hf.2 [i]) (hg.2 [i]) (h i)) z
  exact congrFun (additiveExt (f := fun x => f x ys) (g := fun x => g x ys)
    (fun x y => hf.1 x y ys) (fun x y => hg.1 x y ys) (rear ys)) xs

private theorem extendReadings {P V Q W : I → V3 K} (h : sameReadings P V Q W) :
    sameReadings (total P) (total V) (total Q) (total W) := by
  have hp := biaddExt (mixedAdd P P) (mixedAdd Q Q) (by
    intro i j
    simpa only [mixedGram, single] using (h i j).1)
  have hv := biaddExt (mixedAdd V V) (mixedAdd W W) (by
    intro i j
    simpa only [mixedGram, single] using (h i j).2.1)
  have hm := biaddExt (symAdd (mixedAdd P V)) (symAdd (mixedAdd Q W)) (by
    intro i j
    simpa only [sym, mixedGram, single] using (h i j).2.2)
  intro x y
  exact ⟨congrFun (congrFun hp x) y, congrFun (congrFun hv x) y, congrFun (congrFun hm x) y⟩

private theorem restrictGram {P V Q W : I → V3 K}
    (h : mixedGram (total P) (total V) = mixedGram (total Q) (total W)) :
    mixedGram P V = mixedGram Q W := by
  funext i j
  simpa only [mixedGram, single] using congrFun (congrFun h [i]) [j]

private def sample (P V : I → V3 K) (i j : I) : Four K := ⟨P i, P j, V i, V j⟩

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

private theorem sameSample {P V Q W : I → V3 K} (h : sameReadings P V Q W) (i j : I) :
    seen (sample P V i j) = seen (sample Q W i j) := by
  have diag (a : I) : dot (P a) (V a) = dot (Q a) (W a) := by
    have := (h a a).2.2
    grind
  simp only [seen, sample, (h i i).1, (h i j).1, (h j j).1, (h i i).2.1,
    (h i j).2.1, (h j j).2.1, (h i j).2.2, diag]

/-- For any label set, three realizations of the same readings cannot have
three distinct mixed Gram matrices. -/
theorem oneBit [NoNatZeroDivisors K] (P V Q W S U : I → V3 K)
    (h : sameReadings P V Q W) (k : sameReadings P V S U) :
    mixedGram P V = mixedGram Q W ∨ mixedGram P V = mixedGram S U ∨
      mixedGram Q W = mixedGram S U := by
  have tie := global_two _ _ _ (mixedAdd P V) (mixedAdd Q W) (mixedAdd S U)
    (fun x y => local_two _ _ _ (sameSample (extendReadings h) x y)
      (sameSample (extendReadings k) x y))
  exact tie.imp restrictGram (Or.imp restrictGram restrictGram)

end PairMotion
