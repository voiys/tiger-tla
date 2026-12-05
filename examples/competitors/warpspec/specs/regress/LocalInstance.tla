---------------------------- MODULE LocalInstance ----------------------------
\* Definitions only one scope sees, each beside one of the same name here: the unnamed
\* INSTANCE brings in LocalInstanceLib, whose LOCAL Step and Cap only its Bump sees, and
\* LocalInstanceMid's LOCAL INSTANCE brings in a Cap only its Wrap sees. x steps by 2 up to
\* 6, y by 1 up to 3 and z by 1 up to 4
EXTENDS Naturals, LocalInstanceMid

INSTANCE LocalInstanceLib

VARIABLES x, y, z

Step(n) == n + 1
Cap == 3

Init == x = 0 /\ y = 0 /\ z = 0

Next ==
    \/ x' = Bump(x) /\ UNCHANGED <<y, z>>
    \/ y' = (IF Step(y) > Cap THEN 0 ELSE Step(y)) /\ UNCHANGED <<x, z>>
    \/ z' = Wrap(z) /\ UNCHANGED <<x, y>>

Inv == x \in {0, 2, 4, 6} /\ y \in 0..Cap /\ z \in 0..4
=============================================================================
