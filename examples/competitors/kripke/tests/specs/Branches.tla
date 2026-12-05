------------------------------ MODULE Branches ------------------------------
(* Properties whose negations TLC splits into several cases: its count of   *)
(* branches, printed before the search, keeps a case's [] of a state        *)
(* predicate with the rest of its tableau.                                  *)
EXTENDS Naturals

VARIABLE x

Init == x = 0
Next == x' = (x + 1) % 3
Spec == Init /\ [][Next]_x /\ WF_x(Next)

Reaches == <>(x = 2)
Either == IF x = 0 THEN <>(x = 1) ELSE <>(x = 2)
=============================================================================
