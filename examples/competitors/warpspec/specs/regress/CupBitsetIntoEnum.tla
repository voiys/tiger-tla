---- MODULE CupBitsetIntoEnum ----
\* r.val holds None or a set and takes the union with s, a runtime set
EXTENDS Naturals
CONSTANT None
VARIABLES s, r
Init == s = {} /\ r = [val |-> None]
Next == /\ s' = s \cup {1}
        /\ r' = [r EXCEPT !.val = IF @ = None THEN {} ELSE @ \cup s]
Inv == TRUE
====
