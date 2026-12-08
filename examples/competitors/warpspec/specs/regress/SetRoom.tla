---- MODULE SetRoom ----
\* s's members are inferred from what Next stores: x + 100 lists 100 and 101, past the
\* integer room Init's {0} gives, a finite set the universe widens to once
EXTENDS Naturals
VARIABLES x, s
Init == x \in 0..1 /\ s = {0}
Next == \/ /\ s = {0}
           /\ s' = {x + 100}
           /\ UNCHANGED x
        \/ UNCHANGED <<x, s>>
TypeOK == x \in 0..1
====
