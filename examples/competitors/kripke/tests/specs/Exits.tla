------------------------------- MODULE Exits -------------------------------
\* TLCSet("exit", TRUE) in a constraint: the search ends after the state whose
\* expansion set it, with no error and states left on the queue, as TLC; a
\* simulation ends after the step that set it.
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x' = x + 1
Stop == TLCSet("exit", x > 5)
=============================================================================
