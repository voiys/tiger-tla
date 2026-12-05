----------------------------- MODULE Positional -----------------------------
(* A subexpression named by its place, Init!1, gives a variable its value   *)
(* in an initial predicate, as TLC walks it.                                *)
EXTENDS Naturals

VARIABLES x, y

Init == /\ x = 0
        /\ y \in {1, 2}

Start == Init!1 /\ y = 3

Next == x < 2 /\ x' = x + 1 /\ UNCHANGED y

Spec == Start /\ [][Next]_<<x, y>>
=============================================================================
