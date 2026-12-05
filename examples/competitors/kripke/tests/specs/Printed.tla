---------------------------- MODULE Printed ----------------------------
\* A specification that prints during the search (PrintT in an
\* invariant): under -tui its lines go to the view and the run's log,
\* not over the view.
EXTENDS Naturals, TLC

VARIABLE x

Init == x = 0
Next == x' = (x + 1) % 3
Spec == Init /\ [][Next]_x

Shown == PrintT(<<"x", x>>)
======================================================================
