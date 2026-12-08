---- MODULE WitnessNested ----
\* A disjunct of ENABLED's \E with an \E of its own: TLC walks j for one i before the second
\* disjunct at that i, which divides by zero at i = 1 unless the first witnessed at i = 1
EXTENDS Naturals
CONSTANT K
VARIABLES x, n
Init == x = 0 /\ n \in {10, 11}
Next == UNCHANGED <<x, n>>
A == \E i \in 1..n:
       \/ \E j \in 1..n:
            /\ j = 2
            /\ i = K
            /\ x' = 1
            /\ UNCHANGED n
       \/ /\ i = 1
          /\ (1 \div x) = 0
          /\ x' = 1
          /\ UNCHANGED n
Inv == ENABLED A
====
