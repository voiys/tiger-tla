---- MODULE BakeryScale ----
\* Adapted from tlaplus/Examples (https://github.com/tlaplus/Examples)
\* Copyright (c) 2016 The TLA+ project and other contributors (MIT License; see demo/specs/LICENSE)
EXTENDS Integers
CONSTANTS MaxTicket
VARIABLES pc, num, choosing

Procs == {1, 2, 3}

MaxOf(a, b) == IF a >= b THEN a ELSE b

Init ==
    /\ pc = [p \in Procs |-> "idle"]
    /\ num = [p \in Procs |-> 0]
    /\ choosing = [p \in Procs |-> FALSE]

StartChoose(p) ==
    /\ pc[p] = "idle"
    /\ choosing' = [choosing EXCEPT ![p] = TRUE]
    /\ pc' = [pc EXCEPT ![p] = "choose"]
    /\ UNCHANGED num

PickTicket(p) ==
    /\ pc[p] = "choose"
    /\ LET m == MaxOf(num[1], MaxOf(num[2], num[3])) + 1
       IN /\ m <= MaxTicket
          /\ num' = [num EXCEPT ![p] = m]
          /\ choosing' = [choosing EXCEPT ![p] = FALSE]
          /\ pc' = [pc EXCEPT ![p] = "wait"]

EnterCS(p) ==
    /\ pc[p] = "wait"
    /\ \A q \in Procs :
        q = p \/ (~choosing[q] /\ (num[q] = 0 \/ num[p] < num[q] \/ (num[p] = num[q] /\ p < q)))
    /\ pc' = [pc EXCEPT ![p] = "cs"]
    /\ UNCHANGED <<num, choosing>>

ExitCS(p) ==
    /\ pc[p] = "cs"
    /\ num' = [num EXCEPT ![p] = 0]
    /\ pc' = [pc EXCEPT ![p] = "idle"]
    /\ UNCHANGED choosing

Next == \E p \in Procs : StartChoose(p) \/ PickTicket(p) \/ EnterCS(p) \/ ExitCS(p)

MutualExclusion == \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
====
