---- MODULE ActionWitnessOrder ----
\* A [][A]_x property searches A's runtime domain value by value, trying every disjunct at a
\* value before the next: at i = 1 the second disjunct divides by zero, before i = 2 witnesses
\* the first
EXTENDS Naturals
VARIABLES x, n
Init == x = 0 /\ n \in {10, 11}
Next == x' = 1 /\ UNCHANGED n
A == \E i \in 1..n:
       \/ /\ i = 2
          /\ x' = 1
       \/ /\ i = 1
          /\ (1 \div x) = 0
          /\ x' = 1
Prop == [][A]_x
====
