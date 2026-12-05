---- MODULE InternNewNames ----
\* strings built while checking order by when they are first built, not by content
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<"azz97979", "baa97979">>)
TypeOK == q \in Seq(Seq({"azz97979", "baa97979"}))
Bad == Len(q) = 0 \/ (CHOOSE x \in {Tail(q[1][1]), Tail(q[1][2])} : TRUE) # Tail(q[1][1])
====
