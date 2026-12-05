---- MODULE RecordFieldOrderEq ----
\* TLC compares record fields in the order their names were first seen (z before a)
ASSUME "z" = "z"
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == [z |-> 0, a |-> 1] # [z |-> 1, a |-> "s"]
====
