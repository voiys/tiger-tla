------------------------------ MODULE EnumLargeSubset --------------------------
EXTENDS Naturals
CONSTANT Idle
VARIABLE x
Allowed == {S \in SUBSET (1..13) : TRUE}
Init == x \in {{}, Idle}
Next == IF x = Idle
        THEN UNCHANGED x
        ELSE IF x \in Allowed THEN x' = {1} ELSE UNCHANGED x
Inv == x \in {{}, {1}, Idle}
===============================================================================
