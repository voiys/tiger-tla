---- MODULE AssumeFalse ----
\* An assumption false: reported before any state is searched.
EXTENDS Naturals
VARIABLE x
ASSUME 1 + 1 = 3
Init == x = 0
Next == x' = x
====
