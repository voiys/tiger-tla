---- MODULE SetSortSizes ----
\* TLC sorts both sets before it compares their sizes, so sets of different sizes still
\* stop it where one holds two elements it cannot compare
CONSTANT m
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {x, "s"} = {1, 2, 3}
====
