---- MODULE TupleRecordEq ----
\* TLC compares a tuple with a record of its size by their domains, and an index with a
\* field name stops it
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == <<x>> # [a |-> 1]
====
