---- MODULE EnabledInstanceArgInner ----
EXTENDS Naturals
VARIABLES u, v
F(d) == ENABLED (d /\ v' = v + 1)
G == F(u' = u)
H == ENABLED (u' = u /\ v' = v + 1)
K(d) == ENABLED d
L == K(u' = u /\ v' = v + 1)
====
