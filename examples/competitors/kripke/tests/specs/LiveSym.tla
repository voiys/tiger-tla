---------------------------- MODULE LiveSym ----------------------------
\* Liveness under SYMMETRY: a tableau's predicates of a successor are
\* taken of the very successor, and of the state a node leaves, so that
\* a state standing for its permutations makes no fair cycle of its own.
EXTENDS TLC

CONSTANT P

VARIABLE x

Init  == x \in P
Next  == \E p \in P : x' = p
Spec  == Init /\ [][Next]_x /\ WF_x(Next)
Perms == Permutations(P)

Visits == []<>(x \in P)
Leaves == \A p \in P : (x = p) ~> (x # p)
======================================================================
