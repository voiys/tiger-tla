---- MODULE EnabledScopeC ----
VARIABLES c, d
Step == c' = 1 /\ d' = 2
CanGo == ENABLED Step
Same == UNCHANGED c /\ d' = 2
SameGo == ENABLED Same
Check(A) == ENABLED A
====
