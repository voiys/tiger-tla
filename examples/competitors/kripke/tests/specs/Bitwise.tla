------------------------------- MODULE Bitwise -------------------------------
\* A stand-in for the CommunityModules' Bitwise, for tests: kripke gives
\* the local And, Or and Xor that the infix operators apply natively, and
\* Not and shiftR, as TLC's Java overrides do.
LOCAL And(x, y, n, m) == CHOOSE v \in {} : TRUE
LOCAL Or(x, y, n, m) == CHOOSE v \in {} : TRUE
LOCAL Xor(x, y, n, m) == CHOOSE v \in {} : TRUE
x & y == And(x, y, 0, x)
x | y == Or(x, y, 0, x)
x ^^ y == Xor(x, y, 0, x)
Not(a) == CHOOSE v \in {} : TRUE
shiftR(n, pos) == CHOOSE v \in {} : TRUE
=============================================================================
