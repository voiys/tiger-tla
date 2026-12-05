---- MODULE InitAssertFails ----
EXTENDS Integers, Sequences, TLC
VARIABLE x
Init == x = 0 /\ Assert(FALSE, "boom")
Next == x' = x
====
