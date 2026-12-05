---- MODULE SeqElemKindError ----
\* two sequences of one packed type hold <<1>> and <<"s">>, which TLC stops on comparing
EXTENDS Naturals, Sequences
VARIABLE s, t
Init == s = <<>> /\ t = <<>>
Next == \/ s' = <<1>> /\ t' = <<"s">>
        \/ s' = <<"s">> /\ t' = <<1>>
Inv == Len(s) = 0 \/ s # t
====
