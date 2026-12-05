---------------------------- MODULE SubsetNested ----------------------------
\* Membership in a filter, or in SUBSET of one, tests the predicate only
\* where the element is in the set filtered, and a subset stops at the
\* first element outside, so 1 \div 0 is never evaluated
EXTENDS Integers

VARIABLE k

Init == k \in {-2, -1}

Next == UNCHANGED k

Inv == /\ ~({0} \subseteq {n \in {m \in Nat : m <= k} : 1 \div n = 1})
       /\ ~({{-1, 0}} \subseteq SUBSET {n \in Nat : 1 \div n = 1})
==========================================================================
