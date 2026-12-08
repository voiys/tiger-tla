---- MODULE Deep ----
\* Recursion hundreds of calls deep: an operator and a function.
EXTENDS Naturals
RECURSIVE Sum(_)
Sum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)
f[n \in Nat] == IF n = 0 THEN 0 ELSE 1 + f[n - 1]
ASSUME Sum(400) = 80200
ASSUME f[400] = 400
====
