---- MODULE InternSkippedMemoNest ----
\* Q reuses P inside an arm TLC skips, so neither is reused as its value where TLC evaluates it
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<"azz97979", "baa97979">>)
TypeOK == q \in Seq(Seq({"azz97979", "baa97979"}))
P == q[1][1] = "azz97979"
Q == P /\ P
Bad == Len(q) = 0 \/ ((IF Len(q) = 2 THEN P /\ Q ELSE TRUE) /\ ~Q)
====
