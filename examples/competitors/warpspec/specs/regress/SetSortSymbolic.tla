---- MODULE SetSortSymbolic ----
\* TLC sorts a listed set before comparing it even with a set it does not list, and
\* sorting {0, "s"} compares 0 with "s", which stops it
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {x, "s"} # [{0} -> {1}]
====
