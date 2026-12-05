---- MODULE NatDiff ----
\* An infinite set less a listed one, such as Nat \ {0}, kept described and
\* tested for membership, both ways, and as the superset of a constant set
EXTENDS Integers
CONSTANT N
ASSUME N \in Nat \ {0}
ASSUME {1, N} \subseteq Nat \ {0}
VARIABLE x

Init == x = N

Next == x > 0 /\ x' = x - 1

Inv == /\ (x = 0) = (x \notin Nat \ {0})
       /\ x \in Int \ {-3}
====
