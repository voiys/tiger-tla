---- MODULE LocalEnabled ----
\* Lib's LOCAL Can, an ENABLED over a variable its INSTANCE substitutes by a
\* constant, which TLC primes as a variable of its own; Global's Can sits beside
\* it, so renaming Lib's apart must keep the instance's ENABLED scope
EXTENDS Naturals, LocalEnabledGlobal
VARIABLE x
INSTANCE LocalEnabledLib WITH ctr <- 0
Init == x = 0
Next == x < 3 /\ x' = x + 1
Inv == Possible /\ ~UseGlobal
====
