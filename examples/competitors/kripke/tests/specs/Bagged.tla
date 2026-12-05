---------------------------- MODULE Bagged ----------------------------
\* Bags, whose operators kripke evaluates by their definitions, and the
\* domain of the empty bag, which holds no record.
EXTENDS Naturals, Bags

VARIABLE b

Msg == [type |-> "tok"]

Init == b = EmptyBag
Next == /\ BagCardinality(b) < 3
        /\ b' = b (+) SetToBag({Msg})
Spec == Init /\ [][Next]_b

Counted == BagCardinality(b) = CopiesIn(Msg, b)
Domain  == ([type |-> "pl"] \in DOMAIN b) = FALSE
AsSet   == BagToSet(b) = IF b = EmptyBag THEN {} ELSE {Msg}
======================================================================
