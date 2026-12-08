---- MODULE Trailing ----
\* Counter after this module in its file, and Counter.tla beside it: SANY
\* reads the file, so Start is 2.
VARIABLE x
C == INSTANCE Counter WITH c <- x
Init == x = C!Start
Next == UNCHANGED x
Two == x = 2
====
---- MODULE Counter ----
VARIABLE c
Start == 1
====
