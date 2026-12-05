---- MODULE EmptyDomainApply ----
\* the values in box are inferred, so until Next widens them the generator stages vals as
\* the empty set and keep as a function with no domain, applied to a runtime value
EXTENDS Naturals
VARIABLES box, kept
Init == box = {} /\ kept = 0
Next == \/ /\ box = {}
           /\ \E v \in 1..2 : box' = {[val |-> v]}
           /\ kept' = kept
        \/ /\ box # {}
           /\ LET vals == {m.val : m \in box}
              IN \E keep \in [vals -> {7, 8}] :
                   kept' = keep[(CHOOSE m \in box : TRUE).val]
           /\ box' = box
Inv == kept \in {0, 7, 8}
====
