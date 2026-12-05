---- MODULE RecordFieldsBothError ----
\* both fields compare an integer with a string, so TLC stops in either field order
VARIABLE x
Init == x = [a |-> 1, z |-> 2]
Next == UNCHANGED x
Inv == x # [a |-> "s", z |-> "t"]
====
