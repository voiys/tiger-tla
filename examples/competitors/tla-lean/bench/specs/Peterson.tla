------------------------------ MODULE Peterson ------------------------------
EXTENDS Naturals

VARIABLES flag, turn, pc

Procs == {0, 1}
Other(i) == 1 - i

TypeOK == /\ flag \in [Procs -> BOOLEAN]
          /\ turn \in Procs
          /\ pc \in [Procs -> {"a1", "a2", "a3", "cs", "a4"}]

Init == /\ flag = [i \in Procs |-> FALSE]
        /\ turn = 0
        /\ pc = [i \in Procs |-> "a1"]

A1(i) == /\ pc[i] = "a1"
         /\ flag' = [flag EXCEPT ![i] = TRUE]
         /\ pc' = [pc EXCEPT ![i] = "a2"]
         /\ UNCHANGED turn

A2(i) == /\ pc[i] = "a2"
         /\ turn' = Other(i)
         /\ pc' = [pc EXCEPT ![i] = "a3"]
         /\ UNCHANGED flag

A3(i) == /\ pc[i] = "a3"
         /\ (~flag[Other(i)] \/ turn = i)
         /\ pc' = [pc EXCEPT ![i] = "cs"]
         /\ UNCHANGED <<flag, turn>>

CS(i) == /\ pc[i] = "cs"
         /\ pc' = [pc EXCEPT ![i] = "a4"]
         /\ UNCHANGED <<flag, turn>>

A4(i) == /\ pc[i] = "a4"
         /\ flag' = [flag EXCEPT ![i] = FALSE]
         /\ pc' = [pc EXCEPT ![i] = "a1"]
         /\ UNCHANGED turn

Next == \E i \in Procs : A1(i) \/ A2(i) \/ A3(i) \/ CS(i) \/ A4(i)

MutualExclusion == ~(pc[0] = "cs" /\ pc[1] = "cs")
=============================================================================
