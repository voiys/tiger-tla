----------------------------- MODULE MapLazyWide -----------------------------
\* TLC applies a function it never builds at the key alone, however many values the key may
\* take: 1 \div (1 - i) fails only at i = 1
EXTENDS Integers
VARIABLE k
TypeOK == k \in 0..64
InitHolds == k = 0
InitBad == k \in {0, 1}
Next == UNCHANGED k
Inv == [i \in 0..64 |-> 1 \div (1 - i)][k] = 1
=============================================================================
