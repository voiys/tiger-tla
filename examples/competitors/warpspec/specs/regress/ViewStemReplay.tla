---- MODULE ViewStemReplay ----
\* x = 3 and x = 4 share a view, which x = 3 stands for, and both x = 1 and x = 2 step into
\* it. TLC's stem to the cycle at x = 5 is 0 -> 1 -> 3 -> 5 or 0 -> 2 -> {3, 4} -> 5 by its
\* fingerprint order; replaying the second it reaches x = 4, which has no step to x = 5, and
\* stops with "Failed to recover the next state from its fingerprint"
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == \/ x = 0 /\ x' \in {1, 2}
        \/ x = 1 /\ x' = 3
        \/ x = 2 /\ x' = 4
        \/ x = 3 /\ x' = 5
        \/ x \in {4, 5} /\ UNCHANGED x
V == IF x = 4 THEN 3 ELSE x
P == []<>(x # 5)
====
