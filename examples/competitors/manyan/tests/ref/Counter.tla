---- MODULE Counter ----
\* An operator constant, Step(_, _), for an instance to substitute.
EXTENDS Naturals
CONSTANT Step(_, _)
VARIABLE v
Next == Step(v, v') /\ v < 6
====
