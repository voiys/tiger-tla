---- MODULE HeadTailUnreached ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = 0
Next == x' = IF x > 5 THEN Head(Tail(<<>>)) ELSE 0
Spec == Init /\ [][Next]_x
Inv == TRUE
====
