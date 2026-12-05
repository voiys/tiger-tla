---- MODULE SetSortModel ----
\* an untyped model value compares with any value, so TLC sorts {0, m} and the comparison
\* is TRUE
CONSTANT m
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {x, m} # {}
====
