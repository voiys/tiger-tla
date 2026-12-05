---------------------------- MODULE SubSeqFun ----------------------------
\* SubSeq of a function on 1..n, as braf takes it of its fixed-size
\* arrays, with bounds known only at run time
EXTENDS Naturals, Sequences

VARIABLES a, k, out

Init == /\ a \in [1..3 -> {0, 1}]
        /\ k \in 0..3
        /\ out = <<>>

Next == /\ out' = SubSeq(a, 1, k) \o SubSeq(a, k + 1, 3)
        /\ UNCHANGED <<a, k>>

Inv == /\ Len(out) \in {0, 3}
       /\ out # <<>> => \A i \in 1..3 : out[i] = a[i]
==========================================================================
