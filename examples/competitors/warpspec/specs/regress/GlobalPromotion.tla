---- MODULE GlobalPromotion ----
\* x stays an integer, as its enum would have to list y's range, while z still holds None as an enum
EXTENDS Naturals
CONSTANT None
VARIABLES x, y, z, flag
Init == x = 0 /\ y = 0 /\ z = 0 /\ flag = FALSE
Next == /\ IF flag THEN x' = None ELSE x' = y
        /\ IF z = None THEN z' = 0 ELSE z' = None
        /\ UNCHANGED <<y, flag>>
Inv == y \in 0..5000
====
