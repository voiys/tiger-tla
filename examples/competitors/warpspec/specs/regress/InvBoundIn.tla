---- MODULE InvBoundIn ----
\* A TypeOK-style type that Next steps past: the type is a claim to check, so the state past
\* it is encoded and reported as a violation
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Inv == x \in 0..1
====
