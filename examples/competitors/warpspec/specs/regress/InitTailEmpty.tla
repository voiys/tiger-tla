---- MODULE InitTailEmpty ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = Tail(<<>>)
Next == x' = x
Spec == Init /\ [][Next]_x
Inv == TRUE
====
