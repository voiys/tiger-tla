---- MODULE Queue ----
\* Head and Tail guarded by q # <<>>: where the guard is FALSE, the
\* conjunction is FALSE, whatever Head(<<>>) is.
EXTENDS Naturals, Sequences
VARIABLES q, x
Init == q = <<>> /\ x = 0
Send == Len(q) < 2 /\ q' = Append(q, 1) /\ UNCHANGED x
Recv == q # <<>> /\ x' = Head(q) /\ q' = Tail(q)
Next == Send \/ Recv
====
