---- MODULE RedAstraRepeatedAssignment ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Conflict == /\ x = 0
            /\ x' = 1
            /\ x' = 0
Next == Conflict \/ (x' = x)
Zero == x = 0
====
