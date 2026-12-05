---------------------------- MODULE SubsetLazy ----------------------------
\* S \subseteq {n \in Nat : P} tests P only on members of S, as TLC does, so
\* 1 \div 0 is never evaluated
EXTENDS Naturals

VARIABLE S

Init == S \in {{}, {1}}

Next == UNCHANGED S

Inv == S \subseteq {n \in Nat : 1 \div n = 1}
==========================================================================
