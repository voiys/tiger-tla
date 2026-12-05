---- MODULE CommunityStdlib ----
EXTENDS Naturals, Sequences, FiniteSets, TLC, Randomization, Bags, BagsExt, SequencesExt, FiniteSetsExt, Functions, Graphs, Relations
VARIABLE x
Init == x = 0
Next == x' = IF x < 1 THEN x + 1 ELSE 0
Spec == Init /\ [][Next]_x
Add(a, b) == a + b
Inv ==
  /\ x \in Any
  /\ Max({3, 1, 4}) = 4
  /\ Min({3, 1, 4}) = 1
  /\ FoldSet(Add, 0, {1, 2, 3}) = 6
  /\ Snoc(<<1, 2>>, 3) = <<1, 2, 3>>
  /\ Cons(1, <<2, 3>>) = <<1, 2, 3>>
  /\ DOMAIN Restrict([a |-> 1, b |-> 2], {"a"}) = {"a"}
  /\ CopiesIn("a", BagAdd(EmptyBag, "a")) = 1
  /\ Cardinality(RandomSubset(2, {1, 2, 3})) = 2
====
