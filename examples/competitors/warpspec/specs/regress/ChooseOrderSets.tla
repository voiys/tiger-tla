---------------------------- MODULE ChooseOrderSets ----------------------------
\* TLC orders finite sets by size, then member by member, whether they are listed or
\* described as a function set, a product or a record set, so each CHOOSE takes the
\* smaller set and s stays 0
EXTENDS Naturals, FiniteSets
VARIABLE s
F == CHOOSE A \in {[{1, 2} -> {0}], [{3} -> {0, 1}]} : TRUE
P == CHOOSE A \in {{1, 2} \X {0}, {3} \X {0, 1, 2}} : TRUE
R == CHOOSE A \in {[a : {1, 2}, b : {0, 1}], [a : {7}]} : TRUE
Init == s = 0
Next == s' \in (IF Cardinality(F) = 1 /\ Cardinality(P) = 2 /\ Cardinality(R) = 1
                THEN {0} ELSE {0, 1})
==============================================================================
