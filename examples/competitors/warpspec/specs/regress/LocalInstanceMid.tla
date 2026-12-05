-------------------------- MODULE LocalInstanceMid --------------------------
\* Cap comes from a LOCAL INSTANCE, so LocalInstance, which extends this module, does not
\* see it and defines its own
EXTENDS Naturals

LOCAL INSTANCE LocalInstanceCap

Wrap(n) == IF n + 1 > Cap THEN 0 ELSE n + 1
=============================================================================
