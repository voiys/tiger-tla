---- MODULE ExceptGuardedReplacement ----
EXTENDS Integers
CONSTANT NULL
VARIABLES r, tag
Init == r = NULL /\ tag = 0
Next == \/ r' = [f |-> 1] /\ tag' = 1
        \/ r' = [f |-> TRUE, g |-> 0] /\ tag' = 2
Inv == IF tag = 1 THEN [r EXCEPT !.f = @ + 1] = [f |-> 2] ELSE TRUE
====
