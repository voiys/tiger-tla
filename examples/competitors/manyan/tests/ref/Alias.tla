---- MODULE Alias ----
\* TLC prints an ALIAS in place of each state: Shown gives each variable
\* as it is, so the states can be read from it; Hidden leaves y out.
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\ y = 0
Next == x < 3 /\ x' = x + 1 /\ y' = y + x
Inv == y < 3
Shown == [x |-> x, sum |-> x + y, y |-> y, next |-> x']
Hidden == [x |-> x, sum |-> x + y]
====
