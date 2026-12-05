---- MODULE TraceOverflow ----
\* Div divides by zero once x = 2, an error computing a successor that TLC and the generated
\* checker both stop on, printing the behavior up to x = 2
EXTENDS Integers
VARIABLE x
Init == x = 0
Inc == x < 3 /\ x' = x + 1
Div == 10 \div (2 - x) > 0 /\ x' = x
Next == Inc \/ Div
====
