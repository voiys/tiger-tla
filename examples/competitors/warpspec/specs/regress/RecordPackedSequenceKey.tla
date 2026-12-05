---- MODULE RecordPackedSequenceKey ----
EXTENDS Integers, Sequences
VARIABLE s
Init == s = <<0>>
Next == s' = <<0, 0>>
Inv == [[r \in {[f |-> <<0>>]} |-> 7] EXCEPT ![[f |-> s]] = 8]
       = [r \in {[f |-> <<0>>]} |-> IF Len(s) = 1 THEN 8 ELSE 7]
====
