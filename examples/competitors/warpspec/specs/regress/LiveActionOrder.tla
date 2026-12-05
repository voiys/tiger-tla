---- MODULE LiveActionOrder ----
\* Both [][A]_v properties fail on the first level: GoOne's step breaks Second, then GoTwo's
\* breaks First. TLC reports the conjunct the first generated step breaks, not the first listed
EXTENDS Naturals
VARIABLE x

Init == x = 0
GoOne == x = 0 /\ x' = 1
GoTwo == x = 0 /\ x' = 2
Next == GoOne \/ GoTwo

First == [][x' = 1]_x
Second == [][x' = 2]_x
====
