---- MODULE EnabledScopeM ----
\* ENABLED stated here primes w as a variable of its own, but not c and d of J, which J
\* substitutes by w here, nor what a caller passes to Check
VARIABLE w
J == INSTANCE EnabledScopeC WITH c <- w, d <- w
NestedGo == ENABLED J!Step
Check(A) == ENABLED A
====
