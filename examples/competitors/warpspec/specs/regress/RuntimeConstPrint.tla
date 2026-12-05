---- MODULE RuntimeConstPrint ----
\* Definitions at constant level print once, when TLC computes them at startup, however
\* often an invariant, a constraint or Next reads them; one with a parameter prints per call
EXTENDS Naturals, TLC
VARIABLE x
C == Print("c", 2)
P == PrintT("p")
D(y) == Print(<<"d", y>>, y)
Init == x = 0
Next == x < C /\ P /\ x' = D(x) + 1
Inv == PrintT(<<"inv", C>>)
Con == PrintT("con")
====
