---- MODULE InvBoundLt ----
\* An invariant bound Next steps past: the state past it must still be encoded, so the
\* violation reports as one rather than as an encoding overflow
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Inv == x < 2
====
