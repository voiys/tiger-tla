---- MODULE IntBelowInit ----
\* No invariant types x, and Next steps below every value Init gives it: the CONSTRAINT's
\* bound replaces the lower bound guessed from Init, so x encodes down to -3
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\ y = 4
Next == \/ x' = x + 1 /\ y' = y
        \/ x' = x - 1 /\ y' = y
        \/ y > 0 /\ y' = y - 1 /\ x' = x
Bound == x >= -3 /\ x <= 3
====
