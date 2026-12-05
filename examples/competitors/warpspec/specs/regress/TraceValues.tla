---- MODULE TraceValues ----
\* Values a counterexample must print as TLC does: strings with escapes, a function on
\* strings that are not names, a described set a state holds, and a set over more than 64
\* elements, which takes two words
EXTENDS Naturals
CONSTANTS a, b
VARIABLES str, fn, sub, big
Init == /\ str = "say \"hi\"\n\\"
        /\ fn = [k \in {"node-1", "ok"} |-> 0]
        /\ sub \in {SUBSET {a}}
        /\ big = {1}
Next == /\ \E k \in 1..70 : big' = big \cup {k}
        /\ UNCHANGED <<str, fn, sub>>
TypeOK == sub \in {SUBSET {a}}
Inv == 70 \notin big
====
