-------------------------------- MODULE Wrapped --------------------------------
(* Ok <- LooseOk, and LooseOk calls the original Ok through W, an instance
   made in a LET: the root's override is not W's, as in TLC. *)
EXTENDS WrappedLib

VARIABLE x

LooseOk(n) == LET W == INSTANCE WrappedLib IN W!Ok(n) \/ n = 3

Init == x = 0

Next == Ok(x) /\ x' = x + 1
=============================================================================
