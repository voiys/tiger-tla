---------------------------- MODULE DeadlockGate ----------------------------
(***************************************************************************)
(* Bug gate: this spec MUST fail with a deadlock (TLC / ttla exit 11).     *)
(*                                                                         *)
(* A counter climbs to Max and then has no enabled action. The config      *)
(* does not disable deadlock checking, so a checker that silently defaults *)
(* to TLC's `-deadlock` (or never checks deadlock at all) reports success  *)
(* here and fails the gate. The invariant holds in every reachable state,  *)
(* so the only possible violation is the deadlock in state x = Max.        *)
(***************************************************************************)
EXTENDS Naturals

CONSTANT Max

VARIABLE x

TypeOK == x \in 0..Max

Init == x = 0

Next == x < Max /\ x' = x + 1

Spec == Init /\ [][Next]_x
=============================================================================
