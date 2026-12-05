---- MODULE ConcatTwoPacked ----
EXTENDS Naturals, Sequences
VARIABLES s, t
Init == s = <<"a">> /\ t = <<"c">>
Next == s' = <<"b">> /\ t' = <<"d">>
TypeOK == s \in Seq({"a", "b"}) /\ t \in Seq({"c", "d"})
Inv == s \o t = <<s[1], t[1]>>
====
