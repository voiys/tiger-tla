---------------------------- MODULE SubSeqConst ----------------------------
\* SubSeq of a constant function on 1..n with a bound known only at run time
EXTENDS Naturals, Sequences

VARIABLES k, out

Init == k \in 0..3 /\ out = <<>>

Next == out' = SubSeq([i \in 1..3 |-> i * 2], 1, k) /\ UNCHANGED k

Inv == Len(out) <= 3 /\ \A i \in 1..Len(out) : out[i] = 2 * i
==========================================================================
