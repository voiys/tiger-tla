---- MODULE SymActError ----
\* A [][A]_v property that raises an error on the steps from x = b, which TLC never takes: it
\* keeps x = a of the orbit. The search over every state that checks Live takes them and
\* must not evaluate Safety there; Live fails, as TLC finds
EXTENDS Naturals, TLC
CONSTANTS a, b
VARIABLES x, n
P == {a, b}
Init == x \in P /\ n = 0
Next == UNCHANGED x /\ n' = 1 - n
Safety == [][IF x = a THEN TRUE ELSE Assert(FALSE, "safety-only")]_<<x, n>>
Live == <>FALSE
Perms == Permutations(P)
====
