---- MODULE FoldMixedSet ----
EXTENDS Integers
VARIABLE b

RECURSIVE Fold(_)
Fold(t) ==
    IF t = {} THEN 0
    ELSE LET x == CHOOSE y \in t : TRUE
         IN 1 + Fold(t \ {x})

Init == b \in BOOLEAN
Next == UNCHANGED b
Inv == Fold(IF b THEN {1, TRUE} ELSE {1}) = (IF b THEN 2 ELSE 1)
====
