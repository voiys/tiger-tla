---- MODULE RuntimeIntervalPrint ----
\* The bounds of an interval known only at run time are evaluated once per membership
\* test, so what they print is printed once, as TLC prints it
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
Inv == x \in Print("lower", x)..2
====
