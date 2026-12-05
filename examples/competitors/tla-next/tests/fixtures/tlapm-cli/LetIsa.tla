---- MODULE LetIsa ----
EXTENDS TLAPS
THEOREM ASSUME NEW P, NEW Q, P /\ Q
        PROVE LET Both(x, y) == x /\ y
                  Swap(x, y) == Both(y, x)
              IN Swap(P, Q)
  BY Isa
====
