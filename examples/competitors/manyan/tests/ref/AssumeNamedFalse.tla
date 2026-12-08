---- MODULE AssumeNamedFalse ----
\* A named assumption false: checked as the others are.
EXTENDS Naturals
VARIABLE x
ASSUME Sum == 1 + 1 = 3
Init == x = 0
Next == x' = x
====
