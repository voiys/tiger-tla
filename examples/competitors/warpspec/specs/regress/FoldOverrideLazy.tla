---- MODULE FoldOverrideLazy ----
EXTENDS Integers
VARIABLE s

Step(x, a) == x + a
Skip(x, a) == IF x = 1 THEN 42 ELSE (1 \div 0) + a

RECURSIVE Fold(_)
Fold(t) ==
    IF t = {} THEN 0
    ELSE LET x == CHOOSE y \in t : TRUE
         IN Step(x, Fold(t \ {x}))

Init == s \in {{1}, {1, 2}}
Next == UNCHANGED s
Inv == Fold(s) = 42
====
