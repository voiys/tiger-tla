---- MODULE InternSkippedMemo ----
\* P staged first in an arm TLC skips is not reused as its value where TLC evaluates it
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<"azz97979", "baa97979">>)
TypeOK == q \in Seq(Seq({"azz97979", "baa97979"}))
P == q[1][1] = "azz97979"
Bad == Len(q) = 0 \/ ((IF Len(q) = 2 THEN P ELSE TRUE) /\ ~P)
====
