---- MODULE SparseFnKeyClash ----
\* TLC compares functions key by key, so a function on {{TRUE}} against a member's on
\* {{1}} compares {TRUE} with {1}, its evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {[a |-> 1, v |-> {[k \in {{1}} |-> 0]}]}
TypeOK == s \subseteq [a : 1..9999, v : SUBSET [{{1}} -> 0..1]]
Inv == [a |-> 1, v |-> {[k \in {{TRUE}} |-> 0]}] \notin s
====
