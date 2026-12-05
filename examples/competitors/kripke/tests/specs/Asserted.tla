------------------------------ MODULE Asserted ------------------------------
\* A false Assert in the next-state action: TLC's message, its second
\* argument printed as TLC prints values, and TLC's exit status 14.
EXTENDS Naturals, TLC

VARIABLE x

Init == x = 0
Next == x < 3 /\ x' = x + 1 /\ Assert(x' < 2, <<"x too big", x'>>)
=============================================================================
