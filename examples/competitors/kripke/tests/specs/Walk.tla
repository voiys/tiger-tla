-------------------------------- MODULE Walk ---------------------------------
(* How TLC walks an action. A LET definition at constant level that uses  *)
(* its operator's parameter must be evaluated per application, not once.  *)
(* A guard is walked like the action: each true disjunct and each witness *)
(* of an \E in it gives the successor again (TLC counts them generated).  *)
EXTENDS Naturals

CONSTANTS Nodes, Max

VARIABLES q, turn

Init ==
    /\ q = [c \in Nodes \X Nodes |-> 0]
    /\ turn \in Nodes

Ready(n) == turn = n \/ \E m \in Nodes : q[<<m, n>>] > 0

Send(n, m) ==
    LET c == <<n, m>>
    IN  /\ q[c] < Max
        /\ q' = [q EXCEPT ![c] = @ + 1]
        /\ turn' = m

Next == \E n, m \in Nodes : n /= m /\ Ready(n) /\ Send(n, m)

Spec == Init /\ [][Next]_<<q, turn>>

=============================================================================
