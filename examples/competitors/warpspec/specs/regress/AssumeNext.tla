---------------------------- MODULE AssumeNext ----------------------------
\* An ASSUME whose evaluation fails stops TLC before any state, also in a
\* spec with behaviors
EXTENDS Naturals

VARIABLE x

ASSUME {} \subseteq {n \in (1 \div 0) : TRUE}

Init == x = 0

Next == UNCHANGED x
==========================================================================
