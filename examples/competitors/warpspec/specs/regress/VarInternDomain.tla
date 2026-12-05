---- MODULE VarInternDomain ----
EXTENDS Integers
CONSTANT NULL
VARIABLES x, history
Init == x \in {NULL} \cup [f : 0..64] /\ history = {}
Next == UNCHANGED x /\ history' = history \cup {{x}}
Inv == /\ x = NULL \/ DOMAIN x = {"f"}
       /\ history = {} \/ {x} \in history
====
