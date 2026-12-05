---- MODULE SetRuntimeLiteral ----
\* a set literal with a runtime element: TLC compares 0 with "s" and stops
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {x} # {"s"}
====
