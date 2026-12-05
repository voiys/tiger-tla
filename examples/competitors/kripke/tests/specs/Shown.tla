------------------------------ MODULE Shown ------------------------------
(* A counterexample printed through TLC's -view, -difftrace and -userFile. *)
EXTENDS Naturals, TLC
VARIABLES x, y, z

Init == x = 0 /\ y = 0 /\ z = "s" /\ PrintT("init")
Next == \/ x < 3 /\ x' = x + 1 /\ UNCHANGED <<y, z>>
        \/ x = 1 /\ y = 0 /\ y' = 1 /\ UNCHANGED <<x, z>>

Pair == <<z, x>>
Fields == [s |-> x, t |-> y]
Alias == [xx |-> x]
Inv == x + y < 3
=============================================================================
