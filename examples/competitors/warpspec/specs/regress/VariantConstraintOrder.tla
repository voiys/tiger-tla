------------------------- MODULE VariantConstraintOrder -------------------------
\* TLC evaluates Bound's conjuncts in order, so reading m.q from [done |-> TRUE] is its
\* error before x <= 0 would prune the successor
EXTENDS Naturals
VARIABLES m, x
TypeOK == m \in [q : Nat] \cup [done : BOOLEAN]
Init == m = [q |-> 0] /\ x = 0
Next == m' = [done |-> TRUE] /\ x' = 1
Bound == m.q >= 0 /\ x <= 0
\* the same order holds when an operator names the field
Key == "q"
KeyBound == m[Key] >= 0 /\ x <= 0
\* and when the key reaches the record through an operator's parameter
Get(r, k) == r[k]
ParamBound == Get(m, "q") >= 0 /\ x <= 0
==============================================================================
