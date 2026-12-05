---- MODULE NestedPromotion ----
\* the record field stays an integer, as r.val = None is never reached and y is too wide to list
EXTENDS Naturals
CONSTANT None
VARIABLES r, y, flag
Init == r = [val |-> 0] /\ y = 0 /\ flag = FALSE
Next == \/ /\ flag /\ r' = [val |-> None] /\ UNCHANGED <<y, flag>>
        \/ /\ ~flag /\ r' = [val |-> y] /\ UNCHANGED <<y, flag>>
Inv == y \in 0..5000
====
