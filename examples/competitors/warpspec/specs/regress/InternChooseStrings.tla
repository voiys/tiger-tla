---- MODULE InternChooseStrings ----
\* CHOOSE over interned strings follows TLC's order, by when TLC first met each
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1
        /\ q' = Append(q, <<"zz97979", "aa97979">>)
TypeOK == q \in Seq(Seq({"zz97979", "aa97979"}))
Bad == Len(q) = 0 \/ (CHOOSE x \in {q[1][1], q[1][2]} : TRUE) = "zz97979"
====
