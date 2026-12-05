---- MODULE VarExceptDynamicKey ----
EXTENDS Integers
VARIABLES x, key

Init == x = [f |-> 0] /\ key \in {"f", "missing"}
Next == /\ UNCHANGED key
        /\ \/ \E k \in 0..64 : x' = [f |-> k]
           \/ x' = [g |-> 0]
Inv == IF DOMAIN x = {"f"}
       THEN [x EXCEPT ![key] = @ + 1] = (IF key = "f" THEN [f |-> x.f + 1] ELSE x)
       ELSE TRUE
====
