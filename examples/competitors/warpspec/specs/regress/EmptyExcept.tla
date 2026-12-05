---- MODULE EmptyExcept ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES g, x
Init == g = [p \in Procs |-> 0] /\ x = 0
Next == x < 2 /\ x' = x + 1 /\ g' = [g EXCEPT ![CHOOSE p \in Procs \cup {"z"} : TRUE] = 7]
====
