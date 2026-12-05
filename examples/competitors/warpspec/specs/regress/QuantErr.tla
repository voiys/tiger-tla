---------------------------- MODULE QuantErr ----------------------------
\* TLC stops \E at its first witness and \A at its first counterexample, so the
\* division by zero for i = 2 at x = 1 is never evaluated
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Ex == (\E i \in 1..2 : (i = 1 /\ x = 1) \/ 10 \div (x - 1) # 0) = TRUE
All == (\A i \in 1..2 : (i = 1 => x # 1) /\ 10 \div (x - 1) # 0) = (x # 1)
=============================================================================
