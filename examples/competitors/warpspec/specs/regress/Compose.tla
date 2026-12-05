------------------------------- MODULE Compose -------------------------------
\* Action composition A \cdot B (TLC with -Dtlc2.tool.impl.Tool.cdot=true): B
\* reads the state A produced, each of A's successors counts as generated, and a
\* fork in A yields B's successors once per branch
EXTENDS Naturals
VARIABLES x, y

Init == x = 0 /\ y = 0

Inc == x' = x + 1 /\ y' = y
Halve == x' = x \div 2 /\ y' = y + 1
Shift == /\ \/ x' = x + 2
            \/ x' = x + 3
         /\ UNCHANGED y
Twice == (x = 0 \/ x = 1) /\ x' = x + 1 /\ UNCHANGED y

Next == \/ Inc
        \/ Inc \cdot Halve
        \/ Shift \cdot (Halve \/ Inc)
        \/ Twice \cdot Inc

Constraint == x <= 6 /\ y <= 3
Inv == x <= 10
==============================================================================
