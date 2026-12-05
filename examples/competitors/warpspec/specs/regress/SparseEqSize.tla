---- MODULE SparseEqSize ----
\* TLC finds sets of different sizes unequal without comparing their members, so a set of
\* two Booleans is unequal to a sparse set of one integer
EXTENDS Naturals
VARIABLES a, b
Init == a = BOOLEAN /\ b = {1}
Next == UNCHANGED <<a, b>>
TypeOK == /\ a \subseteq BOOLEAN
          /\ b \subseteq 0..9999
Inv == a # b
====
