---------------------------- MODULE VarNullFunEq ----------------------------
(* x is NULL or one of 65 records, so it is typed as a variant record. TLC   *)
(* finds NULL unequal to every function, the empty one included, from either *)
(* side and in a set's membership test                                       *)
EXTENDS Integers
CONSTANT NULL
VARIABLES x, m

Init == x = NULL /\ m \in {<<>>, [f |-> 1]}
Next == UNCHANGED m /\ \E k \in 0..64 : x' = [f |-> k]

Inv == /\ (x = m) = (x /= NULL /\ x.f = 1 /\ m /= <<>>)
       /\ (m = x) = (x = m)
       /\ (x \in {<<>>, m}) = (x = m)
=============================================================================
