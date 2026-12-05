---- MODULE SetSortTupleRecord ----
\* TLC sorts a set before comparing it, and sorting {<<0>>, [a |-> 1]} compares the record
\* with the tuple, which stops it, whatever the other set holds
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {<<x>>, [a |-> 1]} # {}
====
