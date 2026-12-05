---- MODULE ConstraintBoundHidesField ----
EXTENDS Naturals
VARIABLES m, x
TypeOK == m \in [q : Nat] \cup [done : BOOLEAN] /\ x \in 0..2
Init == m = [q |-> 0] /\ x = 0
Next == /\ m' = IF m.q = 0 THEN [done |-> TRUE] ELSE m
        /\ x' = 2
Within == (IF x > 1 THEN m.q >= 0 ELSE TRUE) /\ x <= 1
====
