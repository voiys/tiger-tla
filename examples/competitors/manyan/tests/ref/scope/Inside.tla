---- MODULE Inside ----
\* Counter inside this module, and Counter.tla beside it: SANY reads the
\* one inside, so Start is 1 and Two is violated.
VARIABLE x
---- MODULE Counter ----
VARIABLE c
Start == 1
====
C == INSTANCE Counter WITH c <- x
Init == x = C!Start
Next == UNCHANGED x
Two == x = 2
====
