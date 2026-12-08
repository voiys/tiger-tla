---- MODULE SparseViewHold ----
EXTENDS Naturals, FiniteSets
VARIABLES phase, x, s
Init == /\ phase = 0
        /\ x = <<"zz", 0>>
        /\ s = {<<"zz", 0>>, <<"aa", 0>>}
Pick == phase = 0 /\ phase' = 1 /\ x' \in s /\ UNCHANGED s
Hold == phase = 1 /\ UNCHANGED <<phase, x, s>>
Next == Pick \/ Hold
TypeOK == /\ phase \in 0..1
          /\ x \in ({"zz", "aa"} \X (0..3000))
          /\ s \subseteq ({"zz", "aa"} \X (0..3000))
          /\ Cardinality(s) <= 4
V == phase
Spec == Init /\ [][Next]_<<phase, x, s>>
Good == []<>(phase = 0 \/ x[1] = "aa")
====
