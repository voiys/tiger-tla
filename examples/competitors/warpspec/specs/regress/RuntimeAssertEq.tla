---- MODULE RuntimeAssertEq ----
\* TLCExt's AssertEq, whose TLA+ definition TLC evaluates: it prints its two values with
\* PrintT when they differ, here in the invariant on the state that fails it
EXTENDS Naturals, TLCExt
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Inv == AssertEq(<<x>>, <<x % 2>>)
====
