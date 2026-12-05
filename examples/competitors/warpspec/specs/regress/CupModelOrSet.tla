---- MODULE CupModelOrSet ----
\* r.s holds the model value None or a set; the union runs only on a set
EXTENDS Integers
CONSTANT None
VARIABLE r
Init == r = [s |-> None]
Next == r' = [r EXCEPT !.s = IF @ = None THEN {} ELSE @ \cup {1}]
====
