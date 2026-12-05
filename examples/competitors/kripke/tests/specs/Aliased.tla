------------------------------- MODULE Aliased -------------------------------
(* ALIAS: a counterexample's states shown as Show's record, x' reading
   the next state of the trace, and the last state's own. *)
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x' = x + 1

Inv == x < 2

Show == [count |-> x, double |-> 2 * x, coming |-> x']
=============================================================================
