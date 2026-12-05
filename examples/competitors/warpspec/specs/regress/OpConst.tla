---- MODULE OpConst ----
\* Instantiated by IdentityInst with Pick <- Pick
EXTENDS Naturals
CONSTANT Pick(_)
Picked(S) == {Pick(x) : x \in S}
====
