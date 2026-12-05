---- MODULE RecLetShadow ----
\* A LET inside a recursive body that redefines Append or \o is the operator the body
\* calls, so F and G always return <<>>
EXTENDS Naturals
RECURSIVE F(_), G(_)
F(n) == LET Append(s, e) == s IN IF n = 0 THEN <<>> ELSE Append(F(n - 1), n)
G(n) == LET s \o t == s IN IF n = 0 THEN <<>> ELSE G(n - 1) \o <<n>>
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 4
Inv == F(x) = <<>> /\ G(x) = <<>>
====
