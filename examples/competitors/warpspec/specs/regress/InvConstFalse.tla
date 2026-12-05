---- MODULE InvConstFalse ----
EXTENDS Naturals
CONSTANT N
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 3
InvA == x > 0
InvB == N > 5
====
