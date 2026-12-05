------------------------------ MODULE ChooseOrderMixed ------------------------------
\* TLC compares a record with a function as two functions, domain size first, so Rf is the
\* record; and it orders an untyped model value before any other value, so Mv is mv. Only
\* then can Next reach s = 1
EXTENDS Naturals, FiniteSets
CONSTANT mv
VARIABLE s
Rf == CHOOSE f \in {[a |-> 0], [i \in {2, 3} |-> 0]} : TRUE
Mv == CHOOSE x \in {mv, 1} : TRUE
Init == s = 0
Next == s' \in (IF Cardinality(DOMAIN Rf) = 1 /\ Mv = mv THEN {0, 1} ELSE {0})
==============================================================================
