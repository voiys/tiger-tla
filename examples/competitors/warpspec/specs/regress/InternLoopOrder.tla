---- MODULE InternLoopOrder ----
\* \E over two bounds varies the first fastest, as TLC does, so it stops before the error
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 2
        /\ q' = Append(q, <<0>>)
TypeOK == q \in Seq(Seq(Nat))
Bad == Len(q) < 2 \/ (\E x \in DOMAIN q, y \in {1,2} : x = 2 \/ (y = 2 /\ 1 \div 0 = 0))
====
