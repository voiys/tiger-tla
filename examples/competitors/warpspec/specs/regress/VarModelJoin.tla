---------------------------- MODULE VarModelJoin ----------------------------
(* x is NULL or one of 65 records, typed as a variant record, and later      *)
(* takes a's value, NULL or EMPTY, or a record of another field set: each    *)
(* model value and field set joins x's type, inferred from Init and Next,    *)
(* as it is stored                                                           *)
EXTENDS Integers
CONSTANTS NULL, EMPTY
VARIABLES x, a, i

Init == x = NULL /\ a \in {NULL, EMPTY} /\ i \in {0, 7}
Next ==
    /\ UNCHANGED <<a, i>>
    /\ \/ \E k \in 0..64 : x' = [f |-> k]
       \/ x' = a
       \/ x' = IF i = 0 THEN NULL ELSE [g |-> i]

Inv == /\ x = EMPTY => a = EMPTY
       /\ x = [g |-> 7] => i = 7
=============================================================================
