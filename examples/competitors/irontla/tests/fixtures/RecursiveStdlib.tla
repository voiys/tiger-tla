---- MODULE RecursiveStdlib ----
EXTENDS Naturals, Sequences, FiniteSets, TLC, SequencesExt, FiniteSetsExt, Functions
VARIABLE x

RECURSIVE Fact(_)
Fact(n) == IF n = 0 THEN 1 ELSE n * Fact(n - 1)

Init == x = 0
Next == x' = IF x < 2 THEN x + 1 ELSE 0
Spec == Init /\ [][Next]_x

Inv ==
  /\ Fact(5) = 120
  /\ TLCGet("level") >= 0
  /\ Front(<<1, 2, 3>>) = <<1, 2>>
  /\ Last(<<1, 2, 3>>) = 3
  /\ Reverse(<<1, 2, 3>>) = <<3, 2, 1>>
  /\ ToSet(<<1, 2, 2>>) = {1, 2}
  /\ Sum({1, 2, 3}) = 6
  /\ Range([a |-> 1, b |-> 2]) = {1, 2}
====
