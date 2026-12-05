---- MODULE LazyNamed ----
\* A function a definition of no arguments builds over a runtime set is evaluated only where
\* it is applied, as is one a LET defines, so 10 \div 0 at the unused key 0 is never computed
EXTENDS Naturals
VARIABLE s
Init == s = {0, 1}
Next == s' = s
TypeOK == s \subseteq 0..9999
F == [k \in s |-> 10 \div k]
Inv == /\ F[1] = 10
       /\ LET G == [k \in s |-> 10 \div k] IN G[1] = 10
====
