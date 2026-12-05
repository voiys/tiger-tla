---- MODULE SparseRecClash ----
\* TLC compares a record with a member field by field in name order and stops on a Boolean
\* compared with an integer, so a record that matches a member up to such a field is an
\* evaluation error once the sparse set holds that member
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = IF s = {} THEN {[a |-> 1, b |-> 1]} ELSE s
TypeOK == s \subseteq [a : 1..100, b : 1..100]
Inv == [a |-> 1, b |-> TRUE] \notin s
====
