---- MODULE ViewMixedAtoms ----
\* Under a VIEW of x \div 2, Next's successor x = 1 is x = 0's view. TLC tests
\* EventuallyZero's tableau on x = 1 and evaluates RecurringSafe, which divides by zero
\* there, only on x = 0, the state it explores
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = 1
V == x \div 2
EventuallyZero == <> (x = 0)
RecurringSafe == []<> (IF x = 1 THEN 1 \div (x - 1) = 0 ELSE TRUE)
====
