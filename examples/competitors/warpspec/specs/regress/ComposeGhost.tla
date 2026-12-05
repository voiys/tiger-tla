---------------------------- MODULE ComposeGhost ----------------------------
\* TLC counts each successor of A in A \cdot B as generated, and that count keeps
\* a state from being a deadlock: at x = 4 only Inc \cdot Small applies, its B is
\* disabled, and TLC still reports no deadlock
EXTENDS Naturals
VARIABLES x

Init == x = 0
Inc == x' = x + 1
Small == x < 3 /\ x' = x

Next == \/ x < 4 /\ Inc
        \/ Inc \cdot Small
==============================================================================
