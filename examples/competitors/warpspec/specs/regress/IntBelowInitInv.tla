---- MODULE IntBelowInitInv ----
\* x counts down from 0 with no type invariant; the invariant's bound replaces the lower
\* bound guessed from Init, widened one step past it, so the violation is reported
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x - 3
Inv == x > -40
====
