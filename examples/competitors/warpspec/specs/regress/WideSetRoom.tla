---- MODULE WideSetRoom ----
\* s lists x + 100 past the integer room Init's {0} gives, for x in TypeOK's 0..1 and then,
\* once the bound widens to the 2 Next steps to so the violation is checked, 0..2: the one
\* value the wider bound adds is no creep of s's own members
EXTENDS Integers
VARIABLES x, s
Init == /\ x = 0
        /\ s = {0}
Next == /\ x' = 2
        /\ s' = {x + 100}
TypeOK == x \in 0..1
====
