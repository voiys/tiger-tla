---- MODULE EnabledScopeW ----
\* Instantiated bare, so its definitions keep their names
VARIABLES c, d
K == INSTANCE EnabledScopeLevel WITH s <- (ENABLED (c' = 1 /\ d' = 2))
BareGo == K!Read
====
