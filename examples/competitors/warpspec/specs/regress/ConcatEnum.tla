---- MODULE ConcatEnum ----
EXTENDS Naturals, Sequences
VARIABLE s
Init == s = <<"a">>
Next == Len(s) < 3 /\ \/ s' = s \o <<"b">>
                      \/ s' = <<"c">> \o s
Inv == \A i \in 1..Len(s) : s[i] \in {"a", "b", "c"}
====
