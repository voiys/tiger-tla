------------------------------- MODULE Deep -------------------------------
\* A recursion too deep for the stack: an evaluation error, as TLC reports its
\* stack overflow, not an abort.
EXTENDS Integers
VARIABLE x
f[n \in Nat] == IF n = 0 THEN 0 ELSE 1 + f[n - 1]
Init == x = f[30000]
Next == UNCHANGED x
=============================================================================
