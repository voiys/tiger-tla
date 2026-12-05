---------------------------- MODULE Inner ----------------------------
\* The root module extends Lib, a module later in this file, as
\* tlaplus/Examples' braf extends Common: SANY finds it there.
EXTENDS Naturals, Lib

VARIABLE x

Init == x = 0

Next == x' = IF x < Max THEN Step(x) ELSE 0

Bounded == x <= Max
=======================================================================

----------------------------- MODULE Lib ------------------------------
EXTENDS Naturals

Max == 6

Step(n) == n + 2
=======================================================================
