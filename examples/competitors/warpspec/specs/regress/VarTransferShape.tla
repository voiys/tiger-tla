---- MODULE VarTransferShape ----
EXTENDS Integers
CONSTANT NULL
VARIABLES x, y

Init == /\ x \in {NULL} \cup [g : 0..63]
        /\ y \in {NULL} \cup [f : 0..63]
Next == /\ UNCHANGED x
        /\ y' = x
Inv == IF y = NULL THEN TRUE ELSE DOMAIN y \in {{"f"}, {"g"}}
====
