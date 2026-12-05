---- MODULE MemoEnabledChild ----
EXTENDS Naturals
VARIABLE v
Check(a) == \A i \in {0} : v = i
Can == ENABLED (v' \in 0..1 /\ Check(TRUE)' /\ v' = 1)
====
