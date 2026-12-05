----------------------------- MODULE ViewOverride -----------------------------
\* The cfg substitutes Pass for Zero, so TLC fingerprints states by x rather than
\* by 0: x = 1 is a new state, and it violates Inv
EXTENDS Naturals

VARIABLE x

Init == x = 0

Next == x < 2 /\ x' = x + 1

Zero == 0

Pass == x

Inv == x # 1
=============================================================================
