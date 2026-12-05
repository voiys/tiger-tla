--------------------------- MODULE MapLazyOverflow --------------------------
\* a function TLC never builds, applied to a key of more than 64 values: e at another key
\* appends past what the sequence holds, which stops the run where TLC evaluates it, and
\* TLC only evaluates e at k
EXTENDS Integers, Sequences
VARIABLES k, s
TypeOK == /\ k \in 0..64
          /\ s \in {<<>>, <<0>>}
Init == /\ k = 0
        /\ s \in {<<>>, <<0>>}
Next == UNCHANGED <<k, s>>
Inv == [i \in 0..64 |-> IF i = 0 THEN 0 ELSE Len(Append(Append(s, i), i))][k] = 0
=============================================================================
