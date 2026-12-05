---- MODULE VarMapCoerce ----
EXTENDS Integers, TLC
CONSTANT NULL
VARIABLES x, y

Init == /\ x \in {NULL} \cup [f : 0..64]
        /\ y \in {(1 :> 1), (2 :> 2)}
Next == /\ x = NULL
        /\ y' = x
        /\ UNCHANGED x
Inv == y /= NULL
====
