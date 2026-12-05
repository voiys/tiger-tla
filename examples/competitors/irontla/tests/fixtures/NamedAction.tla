---------------------------- MODULE NamedAction ----------------------------
EXTENDS Naturals
VARIABLE v
vars == <<v>>
Init == v = 0
Stay == v = 1 /\ v' = v
FetchPiece == v = 0 /\ v' = 1
Next == Stay \/ FetchPiece
Spec == Init /\ [][Next]_vars
Inv == v = 0
=============================================================================
