---- MODULE LazyConstDom ----
\* A function over a constant domain is evaluated only where it is applied, so 10 \div 0
\* at the unused key 0 is never computed, for a definition, a LET and a runtime key alike
EXTENDS Naturals
VARIABLE x
Init == x = 1
Next == x' = 3 - x
F == [k \in {0, 1, 2} |-> 10 \div k]
G == [k \in {0, 1, 2} |-> x \div k]
Inv == /\ F[1] = 10
       /\ F[x] = 10 \div x
       /\ G[x] = 1
       /\ LET H == [k \in {0, 1} |-> 10 \div k] IN H[1] = 10
====
