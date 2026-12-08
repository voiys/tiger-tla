---- MODULE AngleShortCircuit ----
\* <<A>>_V in an action is A /\ V' # V: A fails on every step, so TLC never evaluates V,
\* which divides by zero where x = 0
EXTENDS Naturals
VARIABLE x
Init == x \in {0, 1}
A == x' # x
V == 1 \div x
Next == /\ UNCHANGED x
        /\ ~<<A>>_V
====
