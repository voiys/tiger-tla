---- MODULE RedFableFanout ----
EXTENDS Integers
VARIABLE x
RECURSIVE Sum(_, _)
Sum(f, n) == IF n = 0 THEN 0 ELSE f[n] + Sum(f, n - 1)
RECURSIVE Fact(_)
Fact(n) == IF n <= 1 THEN 1 ELSE n * Fact(n - 1)
Init == x = [i \in 1..4 |-> 0]
Next == \E i \in 1..4, v \in 0..4 : x' = [x EXCEPT ![i] = v]
SumInv == Sum(x, 4) \in 0..16
FactInv == Fact(Sum(x, 4) % 6) <= 120
====
