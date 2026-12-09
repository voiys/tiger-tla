------------------------------ MODULE PorProcs ------------------------------
(***************************************************************************)
(* Bucket 4B: certified partial-order reduction (`ttla --por`, Mode B).    *)
(* Four independent counters, each owned by one action. The invariants     *)
(* only read `a`, so the b/c/d components are invisible and POR can commit *)
(* to ample sets. Configs:                                                 *)
(*   PorSafe.cfg     - AInRange holds          (rc = 0)                    *)
(*   PorBug.cfg      - ANeverDone is violated  (rc = 12)                   *)
(*   PorDeadlock.cfg - deadlock when all done  (rc = 11)                   *)
(***************************************************************************)
EXTENDS Naturals

CONSTANT K

VARIABLES a, b, c, d

vars == <<a, b, c, d>>

StepA == a < K /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>
StepB == b < K /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>
StepC == c < K /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>
StepD == d < K /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>

Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0

Next == StepA \/ StepB \/ StepC \/ StepD

Spec == Init /\ [][Next]_vars

AInRange == a \in 0..K

ANeverDone == a # K
=============================================================================
