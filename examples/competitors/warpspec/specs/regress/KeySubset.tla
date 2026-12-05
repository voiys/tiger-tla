---- MODULE KeySubset ----
\* TypeOK types f as [K -> SUBSET 1..6] and narrows each f[k] to a subset of Nbr(k); the IF
\* selects between {} and a set literal whose element is known only at run time
EXTENDS Naturals
K == {1, 2}
Nbr(k) == IF k = 1 THEN {2, 3} ELSE {4, 5, 6}
VARIABLES f, x
TypeOK == /\ f \in [K -> SUBSET (1..6)]
          /\ \A k \in K : f[k] \subseteq Nbr(k)
          /\ x \in 1..6
Init == f = [k \in K |-> {}] /\ x = 2
Next == \E k \in K : \E y \in Nbr(k) :
          /\ x' = y
          /\ f' = [f EXCEPT ![k] = IF x \in Nbr(k) THEN {x} ELSE {}]
====
