---- MODULE IfIntSingleton ----
EXTENDS Naturals
P == {2}
VARIABLES k, seen
TypeOK == /\ k \in 0..3
          /\ seen \subseteq 0..3
Init == k = 0 /\ seen = {}
Next == /\ k < 3
        /\ k' = k + 1
        /\ seen' = seen \cup (IF k \in P THEN {k} ELSE {})
====
