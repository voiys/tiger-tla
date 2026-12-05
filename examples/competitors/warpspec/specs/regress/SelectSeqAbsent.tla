---- MODULE SelectSeqAbsent ----
\* SelectSeq calls its test only on the elements s holds, so a test TLC would stop on
\* for an element is never called on an empty s
EXTENDS Integers, Sequences
VARIABLE s
Init == s = <<>>
Next == UNCHANGED s
TypeOK == s \in Seq(0..2) /\ Len(s) <= 2
Inv == Len(SelectSeq(s, LAMBDA e : e = "s")) = 0
====
