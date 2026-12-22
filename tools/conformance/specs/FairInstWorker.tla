---- MODULE FairInstWorker ----
EXTENDS Integers
VARIABLE s

Init == s = 0
Advance == s < 2 /\ s' = s + 1
Next == Advance \/ (s = 2 /\ UNCHANGED s)
WorkerSpec == Init /\ [][Next]_s /\ WF_s(Advance)
WorkerUnfair == Init /\ [][Next]_s
Done == <>(s = 2)
====
