---- MODULE VarInternEq ----
EXTENDS Integers
CONSTANT NULL
VARIABLES x, history

Init == x \in {NULL} \cup [f : 0..64] /\ history = {}
Next == /\ UNCHANGED x
        /\ history' = history \cup {{x}}
Inv == history = {} \/ {x} \in history
====
