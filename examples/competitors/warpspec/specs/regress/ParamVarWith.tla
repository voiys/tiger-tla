---------------------------- MODULE ParamVarWith ----------------------------
\* A parameter named like a variable of the instantiated module, which an
\* explicit WITH substitutes instead, so the argument goes unread
EXTENDS Naturals

VARIABLES x, z

---- MODULE Inner ----
VARIABLE v
Step == v' = v + 1
====

P(v) == INSTANCE Inner WITH v <- x

Init == x = 0 /\ z = 0

Next == x < 3 /\ P(z)!Step /\ UNCHANGED z

Inv == x <= 3 /\ z = 0
==========================================================================
