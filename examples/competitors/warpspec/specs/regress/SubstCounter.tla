---- MODULE SubstCounter ----
\* Instanced by SubstScope with its variable bound to one of the outer module's
EXTENDS Naturals
CONSTANT Max
VARIABLE ctr
Step == 1
Init == ctr = 0
Next == ctr < Max /\ ctr' = ctr + Step
====
