---------------------------- MODULE Assumptions ----------------------------
(* A module of assumptions alone: no variables, so its configuration names
   no behaviour, and TLC checks the assumptions and finds no state. *)
EXTENDS Naturals

CONSTANT N

ASSUME N \in Nat
ASSUME N * N > N
=============================================================================
