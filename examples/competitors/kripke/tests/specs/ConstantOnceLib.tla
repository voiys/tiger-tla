--------------------------- MODULE ConstantOnceLib ---------------------------
\* The module ConstantOnce extends and instantiates, substituting n.
EXTENDS Naturals

VARIABLE n

Next == n < 3 /\ n' = n + 1
=============================================================================
