---- MODULE InternLoopBool ----
\* a quantifier over interned values whose body is no Boolean is TLC's error
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1
        /\ q' = Append(q, <<1>>)
TypeOK == q \in Seq(Seq(Nat))
Bad == \A i \in DOMAIN q : \A x \in {q[i][1]} : x
====
