---- MODULE SymSeedOrder ----
\* Init lists two members of each orbit, and the one a search keeps is the one it expands:
\* a state with x = b has two successors (Stay and Extra), one with x = a has one. TLC keeps
\* the member Init lists first, x = a, so 128 initial + 64 successors = 192 generated
EXTENDS Naturals, TLC
CONSTANTS a, b
VARIABLES x, y
Init == x \in {a, b} /\ y \in 1..64
Stay == UNCHANGED <<x, y>>
Extra == x = b /\ Stay
Next == Stay \/ Extra
Perms == Permutations({a, b})
TypeOK == x \in {a, b} /\ y \in 1..64
====
