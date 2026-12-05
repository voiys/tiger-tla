--------------------------- MODULE MapProductKey ----------------------------
\* membership in a product: TLC stops on a function that is no tuple whose domain holds a
\* key that is no integer, and finds one on integers outside unless it is a tuple
EXTENDS Integers
VARIABLES d, e
Init == /\ d \in {{"a"}, {"a", "b", "c"}}
        /\ e \in {{1}, {1, 2}}
Next == UNCHANGED <<d, e>>
OnStr == [k \in d |-> 0] \notin (Nat \X Nat)
OnInt == ([k \in e |-> 0] \in (Nat \X Nat)) <=> (e = {1, 2})
=============================================================================
