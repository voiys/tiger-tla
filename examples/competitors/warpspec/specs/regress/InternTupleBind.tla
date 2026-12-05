---- MODULE InternTupleBind ----
\* a tuple bound over interned values takes only tuples of its own length
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1
        /\ q' = Append(q, <<1,2,3>>)
TypeOK == q \in Seq(Seq(Nat))
Bad == \A i \in DOMAIN q : \A <<a,b>> \in {q[i]} : a = 1 /\ b = 2
====
