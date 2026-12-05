------------------------------ MODULE ViewRecord ------------------------------
\* odo counts every step and carry's members are dropped too: View is a record of
\* the position, how many items are carried and whether the walker is far out
EXTENDS Naturals, FiniteSets

Items == {"key", "map"}

VARIABLES pos, carry, odo

Init == pos = [x |-> 0, y |-> 0] /\ carry = {} /\ odo = 0

Move == \E d \in {"x", "y"} :
          /\ pos[d] < 2
          /\ pos' = [pos EXCEPT ![d] = @ + 1]
          /\ UNCHANGED carry
          /\ odo' = odo + 1

Pick == \E i \in Items :
          /\ i \notin carry
          /\ carry' = carry \cup {i}
          /\ UNCHANGED pos
          /\ odo' = odo + 1

Drop == /\ carry # {}
        /\ carry' = {}
        /\ UNCHANGED pos
        /\ odo' = odo + 1

Home == /\ pos # [x |-> 0, y |-> 0]
        /\ pos' = [x |-> 0, y |-> 0]
        /\ UNCHANGED carry
        /\ odo' = odo + 1

Next == Move \/ Pick \/ Drop \/ Home

View == [at |-> pos, items |-> Cardinality(carry), far |-> pos.x + pos.y >= 2]

Inv == Cardinality(carry) <= 2
=============================================================================
