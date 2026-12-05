---- MODULE InternProdStop ----
\* a \A over an arena set stops at its first FALSE instance, before 1 \div 0
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << <<0>>, <<0>> >>
Next == /\ q' = q
        /\ (\A i \in DOMAIN q : i = 2 /\ 1 \div 0 = 0)
TypeOK == q \in Seq(Seq(Nat))
====
