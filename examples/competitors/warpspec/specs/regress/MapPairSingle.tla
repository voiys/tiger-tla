---------------------------- MODULE MapPairSingle ---------------------------
\* domains of up to 2,000 pairs, of integers or of an integer and a Boolean, compared with
\* a single pair: only that pair is compared with each, far fewer than every two pairs
EXTENDS Integers
VARIABLE d
Init == \/ d = {<<0, 0>>}
        \/ d = {<<i, j>> : i \in 0..39, j \in 0..27}
        \/ d = {<<i, b>> : i \in 0..999, b \in BOOLEAN}
Next == UNCHANGED d
Inv == [k \in d |-> 0] /= [k \in {<<0, 0>>} |-> 0] \/ d = {<<0, 0>>}
=============================================================================
