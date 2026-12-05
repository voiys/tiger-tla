---- MODULE FoldMixedNestedUnreached ----
EXTENDS Integers
VARIABLE b
RECURSIVE F(_)
F(s) == IF s = {} THEN 0
        ELSE LET x == CHOOSE e \in s : TRUE
             IN 1 + F(s \ {x})
Init == b = FALSE
Next == UNCHANGED b
Inv == F(IF b THEN {[a |-> 1], [a |-> TRUE]} ELSE {[a |-> 1]}) > 0
====
