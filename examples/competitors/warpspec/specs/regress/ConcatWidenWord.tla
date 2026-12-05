---- MODULE ConcatWidenWord ----
EXTENDS Naturals, Sequences
VARIABLE s
Init == s \in {<<>>, <<"a">>, <<"b">>}
Next == IF Len(s) = 1 THEN s' = s \o <<"c">> ELSE UNCHANGED s
Inv == \A i \in 1..Len(s) : s[i] \in {"a", "b", "c"}
====
