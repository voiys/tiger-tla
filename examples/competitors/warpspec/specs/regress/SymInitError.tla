---- MODULE SymInitError ----
\* An initial property that raises an error on x = b, which TLC never checks: it keeps x = a
\* of the orbit. The search over every state that checks Live meets x = b and must not
\* evaluate InitA there; Live fails on x = a, as TLC finds
EXTENDS TLC
CONSTANTS a, b
VARIABLE x
P == {a, b}
Init == x \in P
Next == UNCHANGED x
InvA == x = a
InitA == IF x = a THEN TRUE ELSE Assert(FALSE, "safety-only")
Live == <>FALSE
Perms == Permutations(P)
====
