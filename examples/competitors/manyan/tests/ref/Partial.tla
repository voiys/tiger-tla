---- MODULE Partial ----
\* Next applies f outside its domain from x = 2: a checker that gives
\* it a value is wrong, and ref says where.
EXTENDS Naturals
VARIABLE x
f == [i \in 0..1 |-> i + 1]
Init == x = 0
Next == x' = f[x]
Inv == x < 5
====
