---- MODULE SymTwist ----
\* Flip leads back to the orbit of the cycle's first state but to the other state of it, so
\* the concrete cycle goes round twice, through x = a and then x = b
EXTENDS TLC
CONSTANTS a, b
VARIABLES x, phase
P == {a, b}
v == <<x, phase>>
Init == x \in P /\ phase = "start"
Enter == phase = "start" /\ phase' = "L" /\ UNCHANGED x
Cross == phase = "L" /\ phase' = "R" /\ UNCHANGED x
Flip == phase = "R" /\ phase' = "L" /\ x' \in P \ {x}
Next == Enter \/ Cross \/ Flip
Spec == Init /\ [][Next]_v /\ WF_v(Next)
Prop == []<>(phase = "start")
Perms == Permutations(P)
====
