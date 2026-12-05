---------------------------- MODULE SubsetBaseCheck ----------------------------
\* The set a filter over Nat ranges over is evaluated, with its errors, though
\* the subset tested is empty: 1 \div k fails where k = 0
EXTENDS Integers

VARIABLE k

Init == k \in {1, 0}

Next == UNCHANGED k

Inv == {} \subseteq {n \in (IF 1 \div k = 1 THEN Nat ELSE Nat) : TRUE}
==========================================================================
