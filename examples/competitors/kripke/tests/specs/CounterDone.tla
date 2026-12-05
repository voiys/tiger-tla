----------------------------- MODULE CounterDone -----------------------------
\* Postconditions of Counter's search, for -postCondition CounterDone!Four.
EXTENDS Naturals, TLC
Four == TLCGet("stats").distinct = 4
Five == TLCGet("stats").distinct = 5
=============================================================================
