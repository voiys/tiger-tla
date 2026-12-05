---- MODULE MapDomOther ----
\* A function whose domain is not the function set's is not in it, and TLC never tests its
\* values against the range, so TRUE is not compared with Nat
EXTENDS Naturals
VARIABLE s
Init == s = {1}
Next == UNCHANGED s
TypeOK == s \subseteq 0..9999
F(S) == [k \in S |-> TRUE]
Inv == F(s) \notin [{2} -> Nat]
====
