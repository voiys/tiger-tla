---- MODULE VarRecExceptKey ----
EXTENDS Integers
CONSTANT NULL
VARIABLES x, key

Init == x = NULL /\ key \in {"f", "missing"}
Next == /\ \E k \in 0..64 : x' = [f |-> k]
        /\ UNCHANGED key
Inv == IF x = NULL THEN TRUE ELSE
        [x EXCEPT ![key] = @ + 1] = (IF key = "f" THEN [f |-> x.f + 1] ELSE x)
====
