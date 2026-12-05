---- MODULE CrossTypeShortCircuit ----
\* TLC compares tuples and sequences by length, then element by element, stopping at the
\* first difference: neither comparison reaches the pair it would stop on
EXTENDS Integers, Sequences
VARIABLES x, s
Init == x = 0 /\ s = <<>>
Next == UNCHANGED <<x, s>>
TypeOK == s \in Seq(0..2) /\ Len(s) <= 2
Inv == <<x, 1>> # <<1, "s">> /\ s # <<"s">>
====
