---- MODULE Peterson ----
EXTENDS Naturals
VARIABLES flag, turn, pc

Procs == {0, 1}
Other(p) == 1 - p

TypeOK ==
  /\ flag \in [Procs -> BOOLEAN]
  /\ turn \in Procs
  /\ pc \in [Procs -> {"idle", "setTurn", "wait", "cs", "exit"}]

Init ==
  /\ flag = [p \in Procs |-> FALSE]
  /\ turn = 0
  /\ pc = [p \in Procs |-> "idle"]

SetFlag(p) ==
  /\ pc[p] = "idle"
  /\ flag' = [flag EXCEPT ![p] = TRUE]
  /\ pc' = [pc EXCEPT ![p] = "setTurn"]
  /\ UNCHANGED turn

SetTurn(p) ==
  /\ pc[p] = "setTurn"
  /\ turn' = Other(p)
  /\ pc' = [pc EXCEPT ![p] = "wait"]
  /\ UNCHANGED flag

EnterCS(p) ==
  /\ pc[p] = "wait"
  /\ (~flag[Other(p)] \/ turn = p)
  /\ pc' = [pc EXCEPT ![p] = "cs"]
  /\ UNCHANGED <<flag, turn>>

LeaveCS(p) ==
  /\ pc[p] = "cs"
  /\ pc' = [pc EXCEPT ![p] = "exit"]
  /\ UNCHANGED <<flag, turn>>

ResetFlag(p) ==
  /\ pc[p] = "exit"
  /\ flag' = [flag EXCEPT ![p] = FALSE]
  /\ pc' = [pc EXCEPT ![p] = "idle"]
  /\ UNCHANGED turn

Next ==
  \E p \in Procs :
    SetFlag(p) \/ SetTurn(p) \/ EnterCS(p) \/ LeaveCS(p) \/ ResetFlag(p)

vars == <<flag, turn, pc>>
Spec == Init /\ [][Next]_vars

MutualExclusion == ~(pc[0] = "cs" /\ pc[1] = "cs")
====
