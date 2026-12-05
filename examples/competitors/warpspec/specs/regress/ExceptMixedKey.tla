---- MODULE ExceptMixedKey ----
EXTENDS Integers
CONSTANT NULL
VARIABLES x, k
Init == x = NULL /\ k \in {1, 2}
Next == /\ UNCHANGED k
        /\ \E v \in 0..64 : x' = [f |-> v]
Inv == IF x = NULL THEN TRUE ELSE [x EXCEPT ![k] = 7] = x
====
