-------------------------- MODULE FoldRegisterOrder --------------------------
(* A fold over a runtime set whose step writes TLC's register 1 before its   *)
(* recursive call: TLC runs the outermost step first, so the register ends   *)
(* at the last member CHOOSE takes, and the invariant fails at once          *)
EXTENDS Integers, FiniteSets, TLC
VARIABLE s

RECURSIVE Last(_)
Last(t) ==
    IF t = {} THEN 0
    ELSE LET x == CHOOSE y \in t : TRUE
         IN IF TLCSet(1, x) THEN Last(t \ {x}) ELSE 0

Init == s \in {{1, 2}, {1, 3}}
Next == UNCHANGED s

Inv == Last(s) = 0 /\ TLCGet(1) = 1
=============================================================================
