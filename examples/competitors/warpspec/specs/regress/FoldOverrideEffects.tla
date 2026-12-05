---- MODULE FoldOverrideEffects ----
EXTENDS Integers, TLC
VARIABLE s

Step(x, a) == x + a
Write(x, a) == IF TLCSet(1, x) THEN a ELSE a

RECURSIVE Fold(_)
Fold(t) ==
    IF t = {} THEN 0
    ELSE LET x == CHOOSE y \in t : TRUE
         IN Step(x, Fold(t \ {x}))

Init == s \in {{1, 2}, {1, 3}}
Next == UNCHANGED s
Inv == Fold(s) = 0 /\ TLCGet(1) = 1
====
