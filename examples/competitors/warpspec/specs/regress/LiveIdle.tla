---- MODULE LiveIdle ----
\* Down is weakly fair and taken inside the cycle 0 -> 1 -> 0, yet x = 0 disables it, so
\* stuttering at x = 0 is fair on its own: the shortest counterexample is that one state
EXTENDS Naturals
VARIABLE x

Init == x = 0
Up == x = 0 /\ x' = 1
Down == x = 1 /\ x' = 0
Next == Up \/ Down

Spec == Init /\ [][Next]_x /\ WF_x(Down)
ReachesTwo == <>(x = 2)
====
