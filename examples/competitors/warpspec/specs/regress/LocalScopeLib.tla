---------------------------- MODULE LocalScopeLib ----------------------------
\* LOCAL definitions that LocalScope, which extends this module, defines again with other
\* meanings: Bump must keep reading these
EXTENDS Naturals

LOCAL Step(n) == n + 2
LOCAL Cap == 6

Bump(n) == IF Step(n) > Cap THEN 0 ELSE Step(n)
=============================================================================
