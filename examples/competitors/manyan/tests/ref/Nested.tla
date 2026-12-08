---- MODULE Nested ----
\* A module inside this one; [A]_v and fairness name its definition.
EXTENDS Naturals
VARIABLE x
---- MODULE Inner ----
VARIABLE y
vars == <<y>>
====
I == INSTANCE Inner WITH y <- x
Next == x < 3 /\ x' = x + 1
Spec == x = 0 /\ [][Next]_I!vars /\ WF_I!vars(Next)
Done == <>(x = 3)
====
