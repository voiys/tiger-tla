---- MODULE MemoEnabledInstance ----
\* a quantifier under ENABLED reads the instance variable primed, so its value
\* differs between the candidate successors and cannot be reused across them
EXTENDS Naturals
VARIABLE x
I == INSTANCE MemoEnabledChild WITH v <- x
Init == x = 0
Next == UNCHANGED x
Inv == I!Can
====
