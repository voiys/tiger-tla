---- MODULE Order ----
\* Init gives z after it reads it: one initial state, which TLC cannot
\* enumerate; ref says unknown, not undefined.
EXTENDS Naturals
VARIABLES y, z
Init == y = z /\ z = 0
Next == UNCHANGED <<y, z>>
====
