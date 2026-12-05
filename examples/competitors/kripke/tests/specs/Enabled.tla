------------------------------- MODULE Enabled -------------------------------
(* ENABLED in an action (Reset only when Inc cannot step) and in an
   invariant, evaluated from the state as TLC does. *)
EXTENDS Naturals

VARIABLES x, y

Inc == x < 3 /\ x' = x + 1 /\ UNCHANGED y

Reset == ~ENABLED Inc /\ y < 2 /\ x' = 0 /\ y' = y + 1

Init == x = 0 /\ y = 0

Next == Inc \/ Reset

Inv == ENABLED Next \/ (x = 3 /\ y = 2)
=============================================================================
