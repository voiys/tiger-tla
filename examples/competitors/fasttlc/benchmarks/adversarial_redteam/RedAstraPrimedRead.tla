---- MODULE RedAstraPrimedRead ----
EXTENDS Naturals
VARIABLES x, y
Init == /\ x = 0
        /\ y = 0
Next == /\ x' = 1 - x
        /\ y' = x'
Agree == x = y
====
