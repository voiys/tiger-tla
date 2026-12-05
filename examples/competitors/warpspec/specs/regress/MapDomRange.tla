---- MODULE MapDomRange ----
\* With the function set's domain, TLC tests each value against the range, and a Boolean
\* tested against Nat is its evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {1}
TypeOK == s \subseteq 0..9999
F(S) == [k \in S |-> TRUE]
Inv == F(s) \notin [{1} -> Nat]
====
