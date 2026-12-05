---------------------------- MODULE Postcondition ----------------------------
\* POSTCONDITION as TLC has it: evaluated after a search that found nothing,
\* reading TLCGet("stats") and its keys; a false one is reported as a false
\* assumption, exit 10, with the counts.
EXTENDS Naturals, TLC

VARIABLE x

Init == x = 0
Next == x < 3 /\ x' = x + 1

Counted == TLCGet("stats").distinct = 4 /\ TLCGet("diameter") = 4
Miscounted == TLCGet("distinct") = 5
=============================================================================
