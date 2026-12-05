---- MODULE CrossTypeEnumErr ----
\* f[2] holds 0 or "on", one enum of mixed kinds: comparing it with f[1] = 0 is
\* TLC's evaluation error once f[2] = "on", which the disjunct after it does not mask
EXTENDS Integers
VARIABLE f
Init == f = [i \in 1..2 |-> 0]
Next == f' = [f EXCEPT ![2] = "on"]
Inv == f[1] = f[2] \/ f[2] = 0
====
