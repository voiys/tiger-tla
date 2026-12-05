---- MODULE RecLetAppendInit ----
\* A LET inside a recursive body that redefines Append is the operator the step calls,
\* so F(x) is <<>> and the invariant fails in the first initial state, as TLC reports
EXTENDS Naturals
RECURSIVE F(_)
F(n) == LET Append(s, e) == s IN IF n = 0 THEN <<>> ELSE Append(F(n - 1), n)
VARIABLE x
Init == x \in 1..2
Next == UNCHANGED x
Inv == F(x) # <<>>
====
