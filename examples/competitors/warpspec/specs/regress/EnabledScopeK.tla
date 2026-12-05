---- MODULE EnabledScopeK ----
CONSTANT Nat
VARIABLE e
KGo == ENABLED (e' = 1)
KNat == e \in Nat
====
