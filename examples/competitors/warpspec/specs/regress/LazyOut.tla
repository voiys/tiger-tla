---- MODULE LazyOut ----
\* F[0] for F over a runtime set without 0 is TLC's error applying a function outside its
\* domain, reported on the first state rather than refused at generation
EXTENDS Naturals
VARIABLE s
Init == s = {1}
Next == UNCHANGED s
TypeOK == s \subseteq 0..9999
F == [k \in s |-> 10 \div k]
Inv == F[0] = 0
====
