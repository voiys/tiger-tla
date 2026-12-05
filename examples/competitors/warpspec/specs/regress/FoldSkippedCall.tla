--------------------------- MODULE FoldSkippedCall ---------------------------
(* Folds over a runtime set whose step skips its recursive call for the      *)
(* first member CHOOSE takes, directly, through a LAMBDA and through a named *)
(* operator. TLC never evaluates the skipped calls, so their division by     *)
(* zero is no error; a step that always recurses is still a plain sum        *)
EXTENDS Integers, FiniteSets
VARIABLE s

RECURSIVE Fold(_)
Fold(t) ==
    IF t = {} THEN 0
    ELSE LET x == CHOOSE y \in t : TRUE
         IN IF x = 1 THEN 42 ELSE (1 \div 0) + Fold(t \ {x})

Reduce(op(_, _), set, acc) ==
    LET f[t \in SUBSET set] ==
        IF t = {} THEN acc
        ELSE LET x == CHOOSE y \in t : TRUE IN op(x, f[t \ {x}])
    IN f[set]

Lazy(x, a) == IF x = 1 THEN 42 ELSE (1 \div 0) + a

Init == s \in {{1}, {1, 2}, {1, 3}}
Next == UNCHANGED s

Inv == /\ Fold(s) = 42
       /\ Reduce(LAMBDA x, a : IF x = 1 THEN 42 ELSE (1 \div 0) + a, s, 0) = 42
       /\ Reduce(Lazy, s, 0) = 42
       /\ Reduce(LAMBDA x, a : x + a, s, 0) = 1 + (IF 2 \in s THEN 2 ELSE IF 3 \in s THEN 3 ELSE 0)
=============================================================================
