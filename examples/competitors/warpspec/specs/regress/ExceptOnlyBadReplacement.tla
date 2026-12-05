---- MODULE ExceptOnlyBadReplacement ----
EXTENDS Integers, TLC
CONSTANT NULL
VARIABLES r, tag
Init == r = NULL /\ tag = 0
Next == \/ r' = [f |-> TRUE] /\ tag' = 1
        \/ r' = [f |-> FALSE, g |-> 0] /\ tag' = 2
Inv == IF tag = 0 THEN TRUE ELSE [r EXCEPT !.f = @ + 1] = r
====
