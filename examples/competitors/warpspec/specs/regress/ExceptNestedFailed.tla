---- MODULE ExceptNestedFailed ----
CONSTANT NULL
VARIABLES r, tag
Init == r = NULL /\ tag = 0
Next == \/ r' = [f |-> [g |-> 1]] /\ tag' = 1
        \/ r' = [f |-> 1, h |-> 0] /\ tag' = 2
Inv == IF tag = 1 THEN [r EXCEPT !.f.g = 2] = [f |-> [g |-> 2]] ELSE TRUE
====
