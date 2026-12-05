------------------------------ MODULE VariantField ------------------------------
\* m switches from [q |-> 0] to [done |-> TRUE]: reading m.q there is TLC's error in an
\* invariant or a constraint; EXCEPT !.q leaves a record without q unchanged; and m is in
\* the record set [q : s] over the state variable s only while it has field q
EXTENDS Naturals
CONSTANT Mode
VARIABLES m, s
TypeOK == m \in [q : Nat] \cup [done : {TRUE}]
Init == m = [q |-> 0] /\ s = {0}
Next == /\ m' = IF Mode = "except" /\ m # [q |-> 0]
                   THEN [m EXCEPT !.q = @ + 1]
                   ELSE [done |-> TRUE]
        /\ s' = s
Bound == m.q >= 0
Inv == m \in [q : s] \/ m = [done |-> TRUE]
==============================================================================
