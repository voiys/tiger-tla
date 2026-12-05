---- MODULE TupleExcept ----
EXTENDS Naturals
VARIABLE f
Init == f = [<<a, b>> \in {1, 2} \X {1, 2} |-> a + b]
Next == f' = [f EXCEPT ![1, 2] = 99]
Spec == Init /\ [][Next]_f
Inv == f[2, 2] = 4 /\ (f[1, 2] = 3 \/ f[1, 2] = 99)
====
