---- MODULE Ungen ----
\* A condition on x' before anything gives x' a value: TLC cannot
\* enumerate it; ref keeps it for when x' is given, and leaves no state
\* out: as with the universe U.
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' > x /\ x' = (x + 1) % 3
U == [x : 0..2]
====
