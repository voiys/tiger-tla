---- MODULE StatelessSpecError ----
EXTENDS Naturals, TLC
Spec == Assert(FALSE, "specification failed")
P == TRUE
====
