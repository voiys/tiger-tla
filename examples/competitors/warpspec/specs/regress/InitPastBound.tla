---------------------------- MODULE InitPastBound ----------------------------
\* Each initial state is past a bound an invariant gives its variable's encoding,
\* so TLC reports that invariant violated by the initial state; the encoding must
\* still hold Init's values, under a CONSTRAINT checked at run time too
EXTENDS Integers, Sequences
VARIABLES i, s
Init == i = -1 /\ s = <<0>>
Next == UNCHANGED <<i, s>>
Bounds == i \in -1..-1
IntInv == i > 0
TypeOK == s \in Seq(0..0) /\ Len(s) <= 1
SeqInv == Len(s) <= 0
=============================================================================
