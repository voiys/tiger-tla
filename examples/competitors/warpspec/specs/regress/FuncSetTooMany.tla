---- MODULE FuncSetTooMany ----
\* An ASSUME over a function set of 25,937,424,601 functions, as CarTalkPuzzle's Model_3 has:
\* the generator refuses it at once, naming the set and its size, rather than listing it
EXTENDS Naturals
VARIABLE x
ASSUME \E f \in [1..5 -> 1..121] : f[1] = 0
Init == x = 0
Next == UNCHANGED x
====
