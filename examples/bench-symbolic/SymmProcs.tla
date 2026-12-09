----------------------------- MODULE SymmProcs -----------------------------
(***************************************************************************)
(* Bucket 4B: certified automatic symmetry (`ttla --auto-symmetry`).       *)
(* Procs is a set of model values and nothing distinguishes its elements,  *)
(* so the state space is symmetric without a SYMMETRY clause in the cfg.   *)
(*   SymmSafe.cfg - correct mutex, Mutex holds          (rc = 0)           *)
(*   SymmBug.cfg  - enter without checking, Mutex fails (rc = 12)          *)
(***************************************************************************)
CONSTANT Procs

VARIABLE pc

Init == pc = [p \in Procs |-> "idle"]

Try(p) == pc[p] = "idle" /\ pc' = [pc EXCEPT ![p] = "wait"]

EnterSafe(p) == /\ pc[p] = "wait"
                /\ \A q \in Procs : pc[q] # "cs"
                /\ pc' = [pc EXCEPT ![p] = "cs"]

EnterBug(p) == pc[p] = "wait" /\ pc' = [pc EXCEPT ![p] = "cs"]

Exit(p) == pc[p] = "cs" /\ pc' = [pc EXCEPT ![p] = "idle"]

NextSafe == \E p \in Procs : Try(p) \/ EnterSafe(p) \/ Exit(p)

NextBug == \E p \in Procs : Try(p) \/ EnterBug(p) \/ Exit(p)

TypeOK == pc \in [Procs -> {"idle", "wait", "cs"}]

Mutex == \A p, q \in Procs : (pc[p] = "cs" /\ pc[q] = "cs") => p = q
=============================================================================
