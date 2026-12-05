-------------------------------- MODULE Viewed --------------------------------
(* VIEW: states are told apart by x alone, so t's values do not make new
   states. *)
EXTENDS Naturals

VARIABLES x, t

Init == x = 0 /\ t = 0

Next == t < 5 /\ x' = (x + 1) % 3 /\ t' = t + 1

View == x
=============================================================================
