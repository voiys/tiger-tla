---- MODULE InternSkippedNames ----
\* a string an IF arm TLC skips builds is not interned, so it cannot take an earlier rank
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<"azz97979", "baa97979">>)
TypeOK == q \in Seq(Seq({"azz97979", "baa97979"}))
Bad == Len(q) = 0 \/ (CHOOSE x \in {IF Len(q) = 2 THEN Tail(q[1][2]) ELSE Tail(q[1][1]), Tail(q[1][2])} : TRUE) # Tail(q[1][1])
====
