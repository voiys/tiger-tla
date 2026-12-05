---------------------------- MODULE SymmetryUnion ---------------------------
(* SYMMETRY over a set that is not a group: the permutations of N and of
   D, but none moving both. TLC takes the group they generate, so every
   state is one orbit. *)
EXTENDS TLC

CONSTANTS N, D

VARIABLES x, y

Init == x \in N /\ y \in D

Next == \/ x' \in N /\ y' = y
        \/ y' \in D /\ x' = x

Sym == Permutations(N) \cup Permutations(D)
=============================================================================
