---- MODULE FairScope ----
\* The ENABLED a fairness formula implies primes the substituted variables of the instances
\* that enclose the module stating it as its own, also when a SPECIFICATION states it
\* inline, but never in an action or formula a caller passes, as TLC evaluates them. With
\* a and b both x, Step can never be taken, yet under C's ENABLED it is always enabled
VARIABLE x
I == INSTANCE FairScopeC WITH a <- x, b <- x
Sub == I!Read
Actual == WF_Sub(I!Step)
Taken == I!Step
Init == x = 0
Next == UNCHANGED x
Plain == Init /\ [][Next]_x
Inline == I!Spec
Never == <>(x = 1)
Held == I!Identity(Actual)
Passed == I!Fair(Taken)
Own == I!Own
====
