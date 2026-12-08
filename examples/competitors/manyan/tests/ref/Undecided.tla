---- MODULE Undecided ----
\* IF and CASE on x' before x' is given: TLC cannot enumerate them; ref
\* takes each branch that may hold, and OTHER unless a guard surely does,
\* and keeps the states the action allows: as with the universe U.
EXTENDS Naturals
VARIABLES x, y, z
Init == x = 0 /\ y = 0 /\ z = 0
Next == /\ IF x' > x THEN y' = 1 ELSE y' = 2
        /\ CASE x' = 1 -> z' = 1 [] x' = 2 -> z' = 2 [] OTHER -> z' = 0
        /\ x' = (x + 1) % 3
Inv == x = 0 => z = 0
U == [x : 0..2, y : 0..2, z : 0..2]
====
