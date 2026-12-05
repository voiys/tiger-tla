---- MODULE KeyTyped ----
\* TypeOK types each key's value with `\A k \in K : f[k] \in 0..2`, not `f \in [K -> 0..2]`;
\* a step past it violates TypeOK, which is reported as TLC reports it
EXTENDS Naturals
CONSTANTS a, b
K == {a, b}
VARIABLE f
TypeOK == \A k \in K : f[k] \in 0..2
Init == f = [k \in K |-> 0]
Next == \E k \in K : f' = [f EXCEPT ![k] = f[k] + 1]
====
