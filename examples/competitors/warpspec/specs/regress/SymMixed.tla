---- MODULE SymMixed ----
\* An invariant and an initial property that are not symmetric: TLC checks them on the first
\* state of each orbit, here x = a, and they hold. The search over every state that checks
\* Live also meets x = b, where they fail, and must not report that; Live fails on a
EXTENDS TLC
CONSTANTS a, b
VARIABLE x
P == {a, b}
Init == x \in P
Next == UNCHANGED x
InvA == x = a
InitA == x = a
Live == <>FALSE
Perms == Permutations(P)
====
