---------------------------- MODULE LivenessGate ----------------------------
(***************************************************************************)
(* Bug gate: this spec MUST fail its temporal property (TLC / ttla exit    *)
(* 13).                                                                    *)
(*                                                                         *)
(* x toggles between 0 and 1 forever under weak fairness, so it never      *)
(* reaches 2 and Reach2 == <>(x = 2) is violated by the lasso 0 -> 1 -> 0. *)
(* Next is always enabled (no deadlock) and TypeOK always holds, so the    *)
(* only possible violation is the liveness one. A checker that silently    *)
(* skips PROPERTIES reports success here and fails the gate.               *)
(***************************************************************************)
EXTENDS Naturals

VARIABLE x

TypeOK == x \in {0, 1}

Init == x = 0

Next == x' = 1 - x

Spec == Init /\ [][Next]_x /\ WF_x(Next)

Reach2 == <>(x = 2)
=============================================================================
