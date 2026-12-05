-------------------------- MODULE MapSeqConstraint --------------------------
\* a function built over a runtime domain 1..n stored in a sequence variable a CONSTRAINT
\* keeps short: the longer one is pruned, as TLC prunes it
EXTENDS Integers, Sequences
VARIABLES s, d
TypeOK == s \in Seq(0..1)
Init == /\ s = <<>>
        /\ d \in {{1}, {1, 2}}
Next == /\ s' = [i \in d |-> 0]
        /\ UNCHANGED d
Small == Len(s) <= 1
=============================================================================
