---- MODULE RecTreeSplit ----
\* Tree recursion (Fib) and mutual recursion (IsEven/IsOdd) over a small runtime
\* integer: no loop computes them, so each call splits into one case per value, also
\* where a recursive predicate guards an action
EXTENDS Naturals
RECURSIVE Fib(_)
Fib(n) == IF n < 2 THEN n ELSE Fib(n - 1) + Fib(n - 2)
RECURSIVE IsEven(_), IsOdd(_)
IsEven(n) == IF n = 0 THEN TRUE ELSE IsOdd(n - 1)
IsOdd(n) == IF n = 0 THEN FALSE ELSE IsEven(n - 1)
VARIABLES x, y
Init == x = 0 /\ y = 0
Next == \/ x < 15 /\ x' = x + 1 /\ y' = Fib(x)
        \/ x > 0 /\ IsEven(x) /\ x' = x \div 2 /\ UNCHANGED y
TypeOK == x \in 0..15 /\ y \in 0..377
Inv == /\ IsEven(x) # IsOdd(x)
       /\ Fib(x) >= x - 1
       /\ y <= Fib(14)
====
