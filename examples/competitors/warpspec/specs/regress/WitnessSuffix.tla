---- MODULE WitnessSuffix ----
\* ENABLED's \E forks into disjuncts, and a conjunct after it walks an \E of its own: TLC
\* walks the conjunct for each disjunct at one i before the next i, so it divides by zero at
\* i = 1 unless a disjunct witnessed the action at i = 1
EXTENDS Naturals
VARIABLES x, n
Init == x = 0 /\ n \in {10, 11}
Next == UNCHANGED <<x, n>>
Prefix(a, b) == \E i \in 1..n:
                  \/ /\ i = 2
                     /\ x' = a
                  \/ /\ i = 1
                     /\ x' = b
A(a, b) == /\ Prefix(a, b)
           /\ \E j \in 1..n : (1 \div x') = 1
           /\ UNCHANGED n
InvErr == ENABLED A(1, 0)
InvOk == ENABLED A(0, 1)
====
