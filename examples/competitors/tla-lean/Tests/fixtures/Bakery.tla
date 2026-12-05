---- MODULE Bakery ----
EXTENDS Naturals
CONSTANT N, MaxNum
VARIABLES choosing, num, pc

Procs == 1..N

MaxOf(f) ==
  CHOOSE m \in 0..MaxNum :
    (\A p \in Procs : f[p] <= m) /\ (\E p \in Procs : f[p] = m)

Before(i, j) ==
  num[i] < num[j] \/ (num[i] = num[j] /\ i < j)

Init ==
  /\ choosing = [p \in Procs |-> FALSE]
  /\ num = [p \in Procs |-> 0]
  /\ pc = [p \in Procs |-> "idle"]

StartChoose(p) ==
  /\ pc[p] = "idle"
  /\ choosing' = [choosing EXCEPT ![p] = TRUE]
  /\ pc' = [pc EXCEPT ![p] = "pick"]
  /\ UNCHANGED num

PickNum(p) ==
  /\ pc[p] = "pick"
  /\ MaxOf(num) < MaxNum
  /\ num' = [num EXCEPT ![p] = MaxOf(num) + 1]
  /\ choosing' = [choosing EXCEPT ![p] = FALSE]
  /\ pc' = [pc EXCEPT ![p] = "wait"]

EnterCS(p) ==
  /\ pc[p] = "wait"
  /\ \A q \in Procs \ {p} : ~choosing[q] /\ (num[q] = 0 \/ Before(p, q))
  /\ pc' = [pc EXCEPT ![p] = "cs"]
  /\ UNCHANGED <<choosing, num>>

LeaveCS(p) ==
  /\ pc[p] = "cs"
  /\ num' = [num EXCEPT ![p] = 0]
  /\ pc' = [pc EXCEPT ![p] = "idle"]
  /\ UNCHANGED choosing

Next ==
  \E p \in Procs :
    StartChoose(p) \/ PickNum(p) \/ EnterCS(p) \/ LeaveCS(p)

MutualExclusion ==
  \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
====
