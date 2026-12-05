-------------------------------- MODULE Scoped --------------------------------
(* Module-scoped configuration entries: ScopedLib's Nat replaced by the
   root's Upto4, and its None (an unbounded CHOOSE) given a model value.
   Gap uses ScopedLib's own copy of -, a standard operator still. *)
EXTENDS Naturals, ScopedLib

VARIABLE x

Upto4 == 0 .. 4

Init == x = 0

Next == x' \in Small \cup {None}

Inv == x = None \/ Gap(x + 1, 1) = x
=============================================================================
