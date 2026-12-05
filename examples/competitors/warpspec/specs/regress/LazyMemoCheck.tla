---- MODULE LazyMemoCheck ----
\* Applying G at 1 leaves no table behind that G[0] then reads without its checks, so
\* x \div 0 there is still TLC's evaluation error
EXTENDS Naturals
VARIABLE x
Init == x = 1
Next == x' = 2
G == [k \in {0, 1} |-> x \div k]
Inv == /\ G[1] = x
       /\ G[0] = 0
====
