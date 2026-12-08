---- MODULE RedFableCaseNoOther ----
EXTENDS Integers
VARIABLES x, y
Name(n) == CASE n = 0 -> "zero" [] n = 1 -> "one" [] n \in {2, 2} -> "two"
Init == x = 0 /\ y = "zero"
Next == x < 5 /\ x' = x + 1 /\ y' = Name(x')
Inv == y = Name(x)
====
