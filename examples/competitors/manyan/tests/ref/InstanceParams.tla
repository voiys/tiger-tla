---- MODULE InstanceParams ----
\* A variable substituted in an instance with parameters is given its
\* value through the substitution, initially, in a step, and kept by
\* UNCHANGED.
EXTENDS Naturals
VARIABLES a, b
I(m) == INSTANCE Tick WITH Max <- m, c <- b
Init == a = 0 /\ I(3)!Init
Next == \/ a' = 1 - a /\ I(3)!Next
        \/ a = 1 /\ a' = 0 /\ I(3)!Stay
====
