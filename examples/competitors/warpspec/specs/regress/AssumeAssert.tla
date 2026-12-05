---------------------------- MODULE AssumeAssert ----------------------------
\* A failed Assert in an ASSUME stops TLC before any state
EXTENDS TLC

VARIABLE x

ASSUME Assert(FALSE, "assumption")

Init == x = 0

Next == UNCHANGED x
==========================================================================
