---- MODULE SetSortStop ----
\* TLC sorts a set before comparing it, and sorting {0, "s"} compares 0 with "s", which
\* stops it, whatever the other set holds
CONSTANT m
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {x, "s"} # {}
====
