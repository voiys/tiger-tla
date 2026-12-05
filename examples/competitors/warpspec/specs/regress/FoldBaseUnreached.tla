-------------------------- MODULE FoldBaseUnreached --------------------------
(* A fold over a runtime set whose base, a sequence, divides by zero where b *)
(* is FALSE, but whose step returns before its recursive call for any member *)
(* but 1, so TLC never reaches the base                                      *)
EXTENDS Integers, FiniteSets
VARIABLES s, b

RECURSIVE Fold(_)
Fold(t) ==
    IF t = {} THEN IF b THEN <<>> ELSE <<1 \div 0>>
    ELSE LET x == CHOOSE y \in t : TRUE
         IN IF x = 1 THEN Fold(t \ {x}) ELSE <<x>>

Init == s \in {{1, 2}, {1, 3}} /\ b \in BOOLEAN
Next == UNCHANGED <<s, b>>

Inv == Fold(s) \in {<<2>>, <<3>>}
=============================================================================
