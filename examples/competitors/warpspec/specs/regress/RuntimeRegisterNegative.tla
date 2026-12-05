---- MODULE RuntimeRegisterNegative ----
\* TLCSet of a negative register is an error evaluating Next, at the first state that reaches it
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1 /\ TLCSet(-1, 0)
====
