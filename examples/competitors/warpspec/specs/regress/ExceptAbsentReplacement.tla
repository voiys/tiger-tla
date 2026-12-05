---- MODULE ExceptAbsentReplacement ----
EXTENDS Integers, TLC
CONSTANT NULL
VARIABLES r, k
Init == r = NULL /\ k = "missing"
Next == \/ r' = [f |-> 1] /\ k' = "f"
        \/ r' = [f |-> TRUE, g |-> 0] /\ k' = "missing"
Inv == IF r = NULL THEN TRUE
       ELSE [r EXCEPT ![k] = @ + 1] = (IF k = "f" THEN [f |-> 2] ELSE r)
====
