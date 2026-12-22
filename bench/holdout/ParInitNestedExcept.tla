---- MODULE ParInitNestedExcept ----
EXTENDS Naturals

CONSTANTS Nodes, MaxCnt

VARIABLES a, b, c, d, e, st

vars == <<a, b, c, d, e, st>>

Init ==
    /\ a \in 0..5
    /\ b \in 0..5
    /\ c \in 0..5
    /\ d \in 0..5
    /\ e \in 0..5
    /\ a + b + c + d + e = 1
    /\ st = [n \in Nodes |-> [cnt |-> 0, flag |-> FALSE, mode |-> 0]]

Step(n) ==
    /\ st[n].cnt < MaxCnt
    /\ st' = [st EXCEPT
        ![n].cnt = @ + 1,
        ![n].flag = ~@,
        ![n].mode = IF st[n].flag THEN 2 ELSE 1]
    /\ UNCHANGED <<a, b, c, d, e>>

Reset(n) ==
    /\ st[n].cnt = MaxCnt
    /\ st' = [st EXCEPT ![n].cnt = 0, ![n].flag = FALSE, ![n].mode = 0]
    /\ UNCHANGED <<a, b, c, d, e>>

Next ==
    \/ \E n \in Nodes : Step(n) \/ Reset(n)
    \/ UNCHANGED vars

SumOK == a + b + c + d + e = 1
StateOK == \A n \in Nodes : st[n].cnt \in 0..MaxCnt /\ st[n].mode \in 0..2
====
