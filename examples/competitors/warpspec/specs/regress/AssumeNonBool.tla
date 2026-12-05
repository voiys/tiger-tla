---------------------------- MODULE AssumeNonBool ----------------------------
\* An ASSUME whose value is not a Boolean stops TLC before any state
VARIABLE x

ASSUME 42

Init == x = 0

Next == UNCHANGED x
==========================================================================
