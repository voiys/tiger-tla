---- MODULE VariantRecordEqStop ----
\* comparing a variant record stops at field a, before the integer-string field b
EXTENDS Integers
VARIABLE r
Init == r = [a |-> 0, b |-> 1]
Next == UNCHANGED r
TypeOK == r \in [a : 0..2, b : Int] \cup [other : BOOLEAN]
Inv == r # [a |-> 1, b |-> "s"]
====
