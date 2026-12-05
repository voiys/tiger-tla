---- MODULE ConcatCutCap ----
EXTENDS Naturals, Sequences
VARIABLE s
Init == s \in {<<>>, <<"a">>}
Next == UNCHANGED s
TypeOK == s \in Seq({"a", "b"}) /\ Len(s) <= 62
Inv == Len(s \o <<"c">>) = Len(s) + 1
====
