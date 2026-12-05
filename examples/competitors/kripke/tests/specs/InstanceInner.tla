---------------------------- MODULE InstanceInner ---------------------------
(* Instantiated by Instance with substitutions. Its assumption holds of
   its own parameters, and TLC does not check it of the substitutes. *)
EXTENDS Naturals

CONSTANT Cap, Step

VARIABLE v, k

ASSUME Cap > 5

Bump == v + Step

Init == v = 0 /\ k = 0

Next == v < Cap /\ v' = Bump /\ UNCHANGED k
=============================================================================
