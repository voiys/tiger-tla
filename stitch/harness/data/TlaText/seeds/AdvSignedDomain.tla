---- MODULE AdvSignedDomain ----
EXTENDS Integers
VARIABLES x, f

Idx == (-3)..3
Init == x = -3 /\ f = [i \in Idx |-> i * 2]

\* Exercises signed interval indexing, negative EXCEPT updates,
\* negative boundary values (-10..10), and TLA+ Euclidean \div and %.
StepWalk ==
    /\ x < 10
    /\ x' = x + 1
    /\ f' = IF x \in Idx
            THEN [f EXCEPT ![x] = IF @ < 0 THEN (@ - 1) ELSE -(@)]
            ELSE f

StepWrap ==
    /\ x = 10
    /\ x' = -10
    /\ f' = [i \in Idx |-> (i - 2) % 5]

Next == StepWalk \/ StepWrap

Inv ==
    /\ x \in (-10)..10
    /\ f \in [Idx -> (-10)..10]
    /\ ((-7) \div 3 = -3) /\ ((-7) % 3 = 2)
    /\ f[-3] \in (-10)..10
====
