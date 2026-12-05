------------------------------- MODULE SpecLib -------------------------------
(* Spec, brought into SpecInstance by an unnamed INSTANCE: its parts are
   under the instance's substitutions there. *)
EXTENDS Naturals

CONSTANT Limit

VARIABLE n

Init == n = 0

Next == n < Limit /\ n' = n + 1

Spec == Init /\ [][Next]_n /\ WF_n(Next)
=============================================================================
