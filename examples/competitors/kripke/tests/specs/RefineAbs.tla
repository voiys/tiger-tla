---------------------------- MODULE RefineAbs ----------------------------
\* The abstract counter that Refine refines.
EXTENDS Naturals

VARIABLE c

Init == c = 0
Next == c' = c + 1
Spec == Init /\ [][Next]_c
======================================================================
