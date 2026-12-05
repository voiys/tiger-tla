---- MODULE RecordKeyExcept ----
EXTENDS Integers
VARIABLE x
Init == x \in 0..1
Next == UNCHANGED x
Inv == [[r \in {[f |-> 0]} |-> 7] EXCEPT ![[f |-> x]] = 8]
       = [r \in {[f |-> 0]} |-> IF x = 0 THEN 8 ELSE 7]
====
