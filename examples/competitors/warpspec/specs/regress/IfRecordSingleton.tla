---- MODULE IfRecordSingleton ----
EXTENDS Naturals
VARIABLES k, msgs
TypeOK == /\ k \in 0..2
          /\ msgs \subseteq [kind : {"a"}, v : 0..2]
Init == k = 0 /\ msgs = {}
Next == /\ k < 2 /\ k' = k + 1
        /\ msgs' = msgs \cup (IF k = 1 THEN {[kind |-> "a", v |-> k]} ELSE {})
====
