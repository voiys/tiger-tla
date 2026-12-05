---- MODULE EnabledLetScopeInner ----
EXTENDS Naturals
VARIABLES u, v
\* the LET is part of the instance's own text, so ENABLED primes u and v apart
Inside == ENABLED (LET d == u' = u /\ v' = v + 1 IN d)
Outside == LET d == u' = u /\ v' = v + 1 IN ENABLED d
====
