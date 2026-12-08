---- MODULE Bag ----
\* Each operator of Bags, which ref reads as TLA+: as manyan, Ok holds.
EXTENDS Bags, Naturals, FiniteSets, TLC
VARIABLE x
Init == x = 0
Next == UNCHANGED x
B == SetToBag({"a","b"}) (+) SetToBag({"a"})
Ok == /\ B["a"] = 2 /\ BagCardinality(B) = 3 /\ CopiesIn("c", B) = 0
      /\ Cardinality(SubBag(B)) = 6 /\ (B (-) SetToBag({"a"})) = SetToBag({"a","b"})
      /\ BagOfAll(LAMBDA e : 1, B) = (1 :> 3) /\ SetToBag({"a"}) \sqsubseteq B /\ BagUnion({B, SetToBag({"b"})})["b"] = 2
      /\ EmptyBag = <<>>
====
