--------------------------- MODULE VarModelSelect ---------------------------
(* IF choosing between x, NULL or one of 65 records typed as a variant       *)
(* record, and a value that is NULL or EMPTY, or the empty tuple             *)
EXTENDS Integers
CONSTANTS NULL, EMPTY
VARIABLES x, a, b

Init == x = NULL /\ a \in {NULL, EMPTY} /\ b \in BOOLEAN
Next == UNCHANGED <<a, b>> /\ \E k \in 0..64 : x' = [f |-> k]

Pick == IF b THEN x ELSE a
Inv == /\ Pick = Pick
       /\ (Pick = EMPTY) = (~b /\ a = EMPTY)
       /\ ((IF b THEN x ELSE <<>>) = <<>>) = ~b
=============================================================================
