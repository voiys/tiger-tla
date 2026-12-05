---- MODULE DeepRecursion ----
\* RECURSIVE operators that nest hundreds of calls deep, with constant arguments and with
\* one split per value of a state variable
EXTENDS Naturals
RECURSIVE Sum(_)
Sum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)
RECURSIVE Cnt(_, _)
Cnt(n, acc) == IF n = 0 THEN acc ELSE Cnt(n - 1, acc + 1)
VARIABLE x
Init == x = Sum(300) % 7
Next == x' = (Cnt(300 + x, 0) + Sum(500)) % 5
Inv == x < 7
====
