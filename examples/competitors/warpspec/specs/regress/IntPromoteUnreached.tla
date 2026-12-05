---- MODULE IntPromoteUnreached ----
\* x is given None only under a guard that never holds; the reachable branch copies y,
\* whose range an invariant states
EXTENDS Naturals
CONSTANT None
VARIABLES x, y, flag
Init == x = 0 /\ y = 0 /\ flag = FALSE
Next == \/ /\ flag /\ x' = None /\ UNCHANGED <<y, flag>>
        \/ /\ ~flag /\ x' = y /\ UNCHANGED <<y, flag>>
Inv == y \in 0..5000
====
