---- MODULE ExceptNullableNestedKey ----
EXTENDS Integers, TLC
CONSTANT NULL
VARIABLES r, b
Init == r = NULL /\ b = FALSE
F == [d \in {<<1>>} |-> 0]
Next == r' = [g |-> F] /\ b' = ~b
Inv == IF r = NULL THEN TRUE ELSE [r EXCEPT !.g[<<b>>] = 1] = r
====
