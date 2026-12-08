---- MODULE Stutter ----
\* No fairness: a behavior may stutter forever at its first state.
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x
P == <>(x = 1)
====
