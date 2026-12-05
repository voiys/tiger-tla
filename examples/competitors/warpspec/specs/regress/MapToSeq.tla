------------------------------ MODULE MapToSeq ------------------------------
\* a function built over a runtime domain stored in a sequence variable: it is one where its
\* domain is 1..n
EXTENDS Integers, Sequences
VARIABLES s, d
TypeOK == s \in Seq(0..1)
Init == /\ s = <<>>
        /\ d \in {{}, {1}}
Next == /\ s' = [i \in d |-> 0]
        /\ UNCHANGED d
=============================================================================
