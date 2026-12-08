---- MODULE BoxEnabledShortCircuit ----
\* ENABLED [A]_V tries A first, which always has a witness, so TLC never evaluates V, which
\* would divide by zero at x = 0
EXTENDS Naturals
VARIABLE x
Init == x \in 0..1
Next == UNCHANGED x
A == x' = 1
V == 1 \div x
Inv == ENABLED [A]_V
====
