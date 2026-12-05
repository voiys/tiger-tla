---- MODULE InvBoundNat ----
\* A Nat type that Next steps below, and an inequality bound on a function's value that
\* Next steps past
EXTENDS Integers
VARIABLES x, f
Init == x = 2 /\ f = [k \in {1, 2} |-> 0]
Next == \/ x' = x - 1 /\ UNCHANGED f
        \/ f[1] < 2 /\ f' = [f EXCEPT ![1] = @ + 1] /\ UNCHANGED x
TypeOK == x \in Nat /\ f \in [{1, 2} -> 0..3]
Inv == f[1] <= 1
====
