---- MODULE RedAstraInitialOrbit ----
EXTENDS TLC
CONSTANTS A, B
VARIABLE owner
Pool == {A,B}
Init == (\E p \in Pool : owner = p) \/ (owner = A)
Next == owner' \in Pool
Perms == Permutations(Pool)
Snapshot == <<owner>>
Inv == owner \in Pool
====
