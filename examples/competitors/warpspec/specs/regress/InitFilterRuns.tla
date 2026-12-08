---- MODULE InitFilterRuns ----
\* An Init that ranges over a filter of a record set, as CoffeeCan's does: 80,600 initial
\* states, more than the generated model lists one by one, so it writes them as runs
EXTENDS Naturals
CONSTANT Max
VARIABLE can
Init == can \in {c \in [black : 0..Max, white : 0..Max] : c.black + c.white \in 1..Max}
Next == /\ can.black > 0
        /\ can' = [can EXCEPT !.black = @ - 1]
TypeOK == can.black + can.white \in 0..Max
====
