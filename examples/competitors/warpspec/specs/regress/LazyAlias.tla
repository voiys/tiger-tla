---- MODULE LazyAlias ----
\* TLC evaluates a function's body only where it is applied, through any operator that
\* stands for it, so 10 \div 0 at the unused key 0 is never computed
EXTENDS Naturals
VARIABLE s
Init == s = {0, 1}
Next == s' = s
TypeOK == s \subseteq 0..9999
F(S) == [k \in S |-> 10 \div k]
Wrap(S) == F(S)
Again(S) == Wrap(S)
Inv == /\ Wrap(s)[1] = 10
       /\ Again(s)[1] = 10
====
