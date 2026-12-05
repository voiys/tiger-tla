-------------------------- MODULE LocalInstanceLib --------------------------
\* LOCAL definitions LocalInstance, which instantiates this module, defines again
EXTENDS Naturals

LOCAL Step(n) == n + 2
LOCAL Cap == 6

Bump(n) == IF Step(n) > Cap THEN 0 ELSE Step(n)
=============================================================================
