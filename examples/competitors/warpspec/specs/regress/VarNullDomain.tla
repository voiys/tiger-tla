---------------------------- MODULE VarNullDomain ----------------------------
(* x is NULL or one of 65 records, typed as a variant record. DOMAIN of a    *)
(* record is its field names, and DOMAIN of NULL is TLC's error in the       *)
(* initial state                                                             *)
EXTENDS Integers
CONSTANT NULL
VARIABLE x

Init == x = NULL
Next == \E k \in 0..64 : x' = [f |-> k]

Inv == IF x = NULL THEN DOMAIN x = {} ELSE DOMAIN x = {"f"}
=============================================================================
